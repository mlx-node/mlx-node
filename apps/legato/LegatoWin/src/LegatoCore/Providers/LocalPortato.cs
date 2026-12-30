using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.RegularExpressions;
using LegatoCore.Model;
using Microsoft.Win32.SafeHandles;

namespace LegatoCore.Providers;

/// <summary>
/// Portato on this computer. Reads <c>%USERPROFILE%\.mlx-node\desktop\inference.json</c> with strict symlink/reparse
/// rejection, NTFS owner/DACL SDDL verification, strict loopback URL check, and live PID verification.
/// </summary>
public sealed class LocalPortato
{
    /// <summary>WritingSettings.HostId for Portato on this Windows PC.</summary>
    public const string HostId = "this-pc";
    /// <summary>Legacy macOS HostId accepted seamlessly for cross-platform settings compatibility.</summary>
    public const string LegacyMacHostId = "this-mac";
    public const string AppName = "Portato";
    public const string PlaceName = "this PC";
    public const string Unnamed = "another computer";

    private const long MaxFileSize = 4 * 1024 * 1024;
    private const string WindowsSystemSid = "S-1-5-18";
    private const string WindowsAdminsSid = "S-1-5-32-544";

    private static readonly Regex DomainSidPrefixRegex = new(@"^(S-1-5-21-\d+-\d+-\d+)-\d+$", RegexOptions.Compiled);

    private static readonly Dictionary<string, string> SddlTrusteeAliases = new(StringComparer.Ordinal)
    {
        ["WD"] = "S-1-1-0", ["CO"] = "S-1-3-0", ["CG"] = "S-1-3-1", ["OW"] = "S-1-3-4",
        ["NU"] = "S-1-5-2", ["IU"] = "S-1-5-4", ["SU"] = "S-1-5-6", ["AN"] = "S-1-5-7",
        ["ED"] = "S-1-5-9", ["PS"] = "S-1-5-10", ["AU"] = "S-1-5-11", ["RC"] = "S-1-5-12",
        ["SY"] = WindowsSystemSid, ["LS"] = "S-1-5-19", ["NS"] = "S-1-5-20", ["WR"] = "S-1-5-33",
        ["BA"] = WindowsAdminsSid, ["BU"] = "S-1-5-32-545", ["BG"] = "S-1-5-32-546", ["PU"] = "S-1-5-32-547",
        ["AO"] = "S-1-5-32-548", ["SO"] = "S-1-5-32-549", ["PO"] = "S-1-5-32-550", ["BO"] = "S-1-5-32-551",
        ["RE"] = "S-1-5-32-552", ["RU"] = "S-1-5-32-554", ["RD"] = "S-1-5-32-555", ["NO"] = "S-1-5-32-556",
        ["MU"] = "S-1-5-32-558", ["LU"] = "S-1-5-32-559", ["IS"] = "S-1-5-32-568", ["CY"] = "S-1-5-32-569",
        ["ER"] = "S-1-5-32-573", ["CD"] = "S-1-5-32-574", ["RA"] = "S-1-5-32-575", ["ES"] = "S-1-5-32-576",
        ["MS"] = "S-1-5-32-577", ["HA"] = "S-1-5-32-578", ["AA"] = "S-1-5-32-579", ["RM"] = "S-1-5-32-580",
        ["UD"] = "S-1-5-84-0-0-0-0-0", ["AC"] = "S-1-15-2-1", ["LW"] = "S-1-16-4096", ["ME"] = "S-1-16-8192",
        ["MP"] = "S-1-16-8448", ["HI"] = "S-1-16-12288", ["SI"] = "S-1-16-16384"
    };

    private static readonly Dictionary<string, int> SddlDomainRelativeRids = new(StringComparer.Ordinal)
    {
        ["RO"] = 498, ["LA"] = 500, ["LG"] = 501, ["DA"] = 512, ["DU"] = 513, ["DG"] = 514, ["DC"] = 515,
        ["DD"] = 516, ["CA"] = 517, ["SA"] = 518, ["EA"] = 519, ["PA"] = 520, ["CN"] = 522, ["RS"] = 553
    };

    public sealed record LocalStatus(bool IsReady, string? RemoteName = null);

    public sealed record EndpointInfo(string Address, string Token, string? RemoteName, string? StartModel)
    {
        public string ProblemAppName =>
            RemoteName == Unnamed ? "Another computer" : RemoteName ?? AppName;

        public string ProblemPlaceName => RemoteName ?? PlaceName;
    }

    public readonly record struct WindowsSddlCheck(bool Ok, bool ProtectedDacl);

    private readonly string _filePath;
    private readonly Func<bool> _isOpen;
    private readonly Func<SafeFileHandle, bool>? _securityValidator;

    public LocalPortato()
        : this(DefaultFilePath(), IsPortatoProcessRunning, securityValidator: null)
    {
    }

    public LocalPortato(
        string filePath,
        Func<bool> isOpen,
        Func<SafeFileHandle, bool>? securityValidator = null)
    {
        _filePath = filePath;
        _isOpen = isOpen;
        _securityValidator = securityValidator;
    }

    public static string DefaultFilePath() =>
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".mlx-node", "desktop", "inference.json");

    public static bool IsLocalHostId(string? hostId) =>
        hostId is HostId or LegacyMacHostId;

    public LocalStatus Status
    {
        get
        {
            var ep = ReadEndpoint();
            return new LocalStatus(ep is not null, ep?.RemoteName);
        }
    }

    public WritingProblem? Problem => ReadEndpoint() is null ? ClosedProblem : null;

    public WritingProblem ClosedProblem =>
        _isOpen() ? WritingProblem.EngineOff(PlaceName) : WritingProblem.HostAway(AppName);

    /// <summary>Returns null when missing, symlink/reparse point, insecure ACL, invalid JSON/URL, or dead PID.</summary>
    public EndpointInfo? ReadEndpoint()
    {
        if (string.IsNullOrEmpty(_filePath)) return null;

        if (OperatingSystem.IsWindows())
            return ReadEndpointWindows();

        return ReadEndpointFallback();
    }

    private EndpointInfo? ReadEndpointWindows()
    {
        // Check ALL ancestor directory components (e.g. %USERPROFILE%\.mlx-node, %USERPROFILE%\.mlx-node\desktop)
        // to reject symlinks/junctions/reparse points before opening.
        var dir = Path.GetDirectoryName(_filePath);
        if (string.IsNullOrEmpty(dir)) return null;
        if (!ValidateAncestorDirectoriesWindows(dir)) return null;

        // Open parent directory handle with FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT
        // to inspect attributes and owner/DACL directly on the handle (zero TOCTOU).
        using var dirHandle = CreateFileW(
            dir,
            READ_CONTROL,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            IntPtr.Zero,
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
            IntPtr.Zero);

        if (dirHandle.IsInvalid) return null;
        if (!GetFileInformationByHandle(dirHandle, out var dirInfo)) return null;
        if ((dirInfo.FileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0
            || (dirInfo.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0)
            return null;

        // Validate parent directory owner/DACL directly on dirHandle when using default Windows validator.
        if (_securityValidator is null && !ValidateHandleSecurityWindows(dirHandle))
            return null;

        // Open atomically with FILE_FLAG_OPEN_REPARSE_POINT so symlinks/junctions are NEVER followed.
        using var handle = CreateFileW(
            _filePath,
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            IntPtr.Zero,
            OPEN_EXISTING,
            FILE_FLAG_OPEN_REPARSE_POINT,
            IntPtr.Zero);

        if (handle.IsInvalid) return null;

        // Verify regular disk file (not pipe/device), not a directory, not a reparse point, size <= 4 MB.
        if (GetFileType(handle) != FILE_TYPE_DISK) return null;
        if (!GetFileInformationByHandle(handle, out var info)) return null;
        if ((info.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) != 0) return null;

        var fileSize = ((long)info.FileSizeHigh << 32) | info.FileSizeLow;
        if (fileSize <= 0 || fileSize > MaxFileSize) return null;

        // Verify Windows NTFS owner and DACL directly on the open handle (zero TOCTOU).
        var isSecure = _securityValidator is not null
            ? _securityValidator(handle)
            : ValidateHandleSecurityWindows(handle);
        if (!isSecure) return null;

        byte[] data;
        try
        {
            using var fs = new FileStream(handle, FileAccess.Read, bufferSize: 4096, isAsync: false);
            using var ms = new MemoryStream((int)Math.Min(fileSize, MaxFileSize));
            var buf = new byte[4096];
            long totalRead = 0;
            while (true)
            {
                var remaining = (MaxFileSize + 1) - totalRead;
                if (remaining <= 0) return null;
                var toRead = (int)Math.Min(buf.Length, remaining);
                var read = fs.Read(buf, 0, toRead);
                if (read == 0) break;
                totalRead += read;
                if (totalRead > MaxFileSize) return null;
                ms.Write(buf, 0, read);
            }
            if (totalRead == 0) return null;
            data = ms.ToArray();
        }
        catch
        {
            return null;
        }

        return ParseEndpointJson(data);
    }

    private static bool ValidateAncestorDirectoriesWindows(string dir)
    {
        string fullDir;
        try
        {
            fullDir = Path.GetFullPath(dir).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        }
        catch
        {
            return false;
        }
        if (string.IsNullOrEmpty(fullDir)) return false;

        string? startBase = null;
        var userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        if (!string.IsNullOrEmpty(userProfile))
        {
            try
            {
                var fullProfile = Path.GetFullPath(userProfile)
                    .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
                if (fullDir.Equals(fullProfile, StringComparison.OrdinalIgnoreCase))
                    return true;
                if (fullDir.StartsWith(fullProfile + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
                    startBase = fullProfile;
            }
            catch
            {
                // Fall back to path root below
            }
        }

        string current;
        string remainder;
        if (startBase is not null)
        {
            current = startBase;
            remainder = fullDir[(startBase.Length + 1)..];
        }
        else
        {
            var root = Path.GetPathRoot(fullDir);
            if (string.IsNullOrEmpty(root)) return false;
            current = root.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
            if (fullDir.Length <= root.Length) return true;
            remainder = fullDir[root.Length..];
        }

        foreach (var segment in remainder.Split([Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar], StringSplitOptions.RemoveEmptyEntries))
        {
            current = current.Length > 0 && current[^1] == Path.DirectorySeparatorChar
                ? current + segment
                : current + Path.DirectorySeparatorChar + segment;
            if (!IsRegularDirectoryWindows(current))
                return false;
        }
        return true;
    }

    private static bool IsRegularDirectoryWindows(string path)
    {
        using var h = CreateFileW(
            path,
            FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            IntPtr.Zero,
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
            IntPtr.Zero);
        if (h.IsInvalid) return false;
        if (!GetFileInformationByHandle(h, out var info)) return false;
        return (info.FileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0
            && (info.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) == 0;
    }

    private EndpointInfo? ReadEndpointFallback()
    {
        try
        {
            var fi = new FileInfo(_filePath);
            if (!fi.Exists || fi.LinkTarget is not null || (fi.Attributes & FileAttributes.ReparsePoint) != 0)
                return null;
            if (fi.Length <= 0 || fi.Length > MaxFileSize) return null;
            var data = File.ReadAllBytes(_filePath);
            return ParseEndpointJson(data);
        }
        catch
        {
            return null;
        }
    }

    internal static EndpointInfo? ParseEndpointJson(byte[] data)
    {
        try
        {
            using var doc = JsonDocument.Parse(data);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object) return null;

            if (!root.TryGetProperty("version", out var verProp)
                || verProp.ValueKind != JsonValueKind.Number
                || !verProp.TryGetDouble(out var version)
                || version != 1)
                return null;

            if (!root.TryGetProperty("url", out var urlProp) || urlProp.ValueKind != JsonValueKind.String)
                return null;
            var address = urlProp.GetString()!;
            if (!IsStrictLoopback(address)) return null;

            if (!root.TryGetProperty("token", out var tokProp) || tokProp.ValueKind != JsonValueKind.String)
                return null;
            var token = tokProp.GetString()!;
            if (!WebProblem.IsUsable(token)) return null;

            if (!root.TryGetProperty("pid", out var pidProp)
                || pidProp.ValueKind != JsonValueKind.Number
                || !pidProp.TryGetInt32(out var pid)
                || !IsAlive(pid))
                return null;

            string? startModel = null;
            if (root.TryGetProperty("startModel", out var startProp) && startProp.ValueKind == JsonValueKind.String)
            {
                var s = startProp.GetString();
                if (!string.IsNullOrEmpty(s)) startModel = s;
            }

            return new EndpointInfo(address, token, ReadRemoteName(root), startModel);
        }
        catch
        {
            return null;
        }
    }

    /// <summary>Exactly <c>http://127.0.0.1:&lt;port&gt;</c>.</summary>
    public static bool IsStrictLoopback(string address)
    {
        const string prefix = "http://127.0.0.1:";
        if (!address.StartsWith(prefix, StringComparison.Ordinal)) return false;
        var portSpan = address.AsSpan(prefix.Length);
        if (portSpan.IsEmpty) return false;
        foreach (var c in portSpan)
        {
            if (!char.IsAsciiDigit(c)) return false;
        }
        return ushort.TryParse(portSpan, out var port) && port > 0 && port.ToString() == portSpan.ToString();
    }

    private static bool IsAlive(int pid)
    {
        if (pid <= 0) return false;
        try
        {
            using var proc = Process.GetProcessById(pid);
            return !proc.HasExited;
        }
        catch (Win32Exception)
        {
            // Access denied implies the process exists (elevated or protected).
            return true;
        }
        catch
        {
            return false;
        }
    }

    private static bool IsPortatoProcessRunning()
    {
        try
        {
            return Process.GetProcessesByName("Portato").Length > 0;
        }
        catch
        {
            return false;
        }
    }

    /// <summary>Detects remote.name or legacy /remote/ or C:\remote\ model paths.</summary>
    internal static string? ReadRemoteName(JsonElement root)
    {
        if (!root.TryGetProperty("remote", out var remoteProp) || remoteProp.ValueKind != JsonValueKind.Object)
        {
            if (root.TryGetProperty("models", out var modelsProp) && modelsProp.ValueKind == JsonValueKind.Array)
            {
                foreach (var model in modelsProp.EnumerateArray())
                {
                    if (model.ValueKind == JsonValueKind.Object
                        && model.TryGetProperty("path", out var pathProp)
                        && pathProp.ValueKind == JsonValueKind.String)
                    {
                        var p = pathProp.GetString()!;
                        if (p.StartsWith("/remote/", StringComparison.Ordinal)
                            || p.StartsWith(@"C:\remote\", StringComparison.OrdinalIgnoreCase))
                        {
                            return Unnamed;
                        }
                    }
                }
            }
            return null;
        }

        var raw = remoteProp.TryGetProperty("name", out var nameProp) && nameProp.ValueKind == JsonValueKind.String
            ? nameProp.GetString() ?? ""
            : "";
        var clean = new string(raw.Where(c => c is not ('\r' or '\n' or '\u0085' or '\u2028' or '\u2029')).Take(80).ToArray());
        return clean.Any(c => !char.IsWhiteSpace(c)) ? clean : Unnamed;
    }

    // -----------------------------------------------------------------------
    // Pure Windows SDDL Validator (1:1 port of packages/server/src/host/desktop-endpoint.ts)
    // -----------------------------------------------------------------------

    /// <summary>
    /// Validates a Windows SDDL security descriptor for per-user privacy:
    /// owner and every Allow ACE strictly restricted to { currentUserSid, SYSTEM (SY), Administrators (BA) }.
    /// </summary>
    public static WindowsSddlCheck IsPrivateWindowsSddl(string sddl, string currentUserSid)
    {
        var text = sddl.Trim();
        var userSid = NormalizeWindowsSid(currentUserSid);
        var domainPrefix = WindowsDomainPrefix(userSid);
        if (string.IsNullOrEmpty(userSid) || !text.StartsWith("O:", StringComparison.Ordinal))
            return new WindowsSddlCheck(false, false);

        var i = 2;
        var ownerStart = i;
        while (i < text.Length && !(i + 1 < text.Length && text[i + 1] == ':' && text[i] is 'G' or 'D' or 'S'))
        {
            if (text[i] is '(' or ')') return new WindowsSddlCheck(false, false);
            i++;
        }
        var actualOwner = NormalizeWindowsSid(text[ownerStart..i], domainPrefix);
        var allowedTrustees = new HashSet<string>(StringComparer.Ordinal) { userSid, WindowsSystemSid, WindowsAdminsSid };
        if (string.IsNullOrEmpty(actualOwner) || !allowedTrustees.Contains(actualOwner))
            return new WindowsSddlCheck(false, false);

        if (i + 1 < text.Length && text[i] == 'G' && text[i + 1] == ':')
        {
            i += 2;
            while (i < text.Length && !(i + 1 < text.Length && text[i + 1] == ':' && text[i] is 'D' or 'S'))
            {
                if (text[i] is '(' or ')') return new WindowsSddlCheck(false, false);
                i++;
            }
        }

        if (!(i + 1 < text.Length && text[i] == 'D' && text[i + 1] == ':'))
            return new WindowsSddlCheck(false, false);
        i += 2;

        var flagsStart = i;
        while (i < text.Length && text[i] != '(' && !(i + 1 < text.Length && text[i] == 'S' && text[i + 1] == ':'))
            i++;
        var (flagsValid, protectedDacl) = ParseDaclFlags(text[flagsStart..i]);
        if (!flagsValid) return new WindowsSddlCheck(false, false);

        var hasAllowedAce = false;
        while (i < text.Length && text[i] == '(')
        {
            i++;
            var aceStart = i;
            while (i < text.Length && text[i] != ')')
            {
                if (text[i] == '(') return new WindowsSddlCheck(false, false);
                i++;
            }
            if (i >= text.Length || text[i] != ')') return new WindowsSddlCheck(false, false);
            var ace = text[aceStart..i];
            i++;

            var parts = ace.Split(';');
            if (parts.Length != 6) return new WindowsSddlCheck(false, false);
            var type = parts[0];
            var trustee = NormalizeWindowsSid(parts[5], domainPrefix);
            if (string.IsNullOrEmpty(trustee)) return new WindowsSddlCheck(false, false);

            if (type == "A")
            {
                if (!allowedTrustees.Contains(trustee)) return new WindowsSddlCheck(false, false);
                hasAllowedAce = true;
            }
            else if (type == "D")
            {
                // Explicit deny ACEs only restrict access.
            }
            else
            {
                return new WindowsSddlCheck(false, false);
            }
        }

        if (!hasAllowedAce) return new WindowsSddlCheck(false, false);
        if (i < text.Length && !(i + 1 < text.Length && text[i] == 'S' && text[i + 1] == ':'))
            return new WindowsSddlCheck(false, false);

        return new WindowsSddlCheck(true, protectedDacl);
    }

    private static string NormalizeWindowsSid(string sid, string? domainPrefix = null)
    {
        var upper = sid.Trim().ToUpperInvariant();
        if (SddlTrusteeAliases.TryGetValue(upper, out var wellKnown)) return wellKnown;
        if (domainPrefix is not null && SddlDomainRelativeRids.TryGetValue(upper, out var rid))
            return $"{domainPrefix}-{rid}";
        return upper;
    }

    private static string? WindowsDomainPrefix(string sid)
    {
        var m = DomainSidPrefixRegex.Match(sid.Trim().ToUpperInvariant());
        return m.Success ? m.Groups[1].Value : null;
    }

    private static (bool Valid, bool ProtectedDacl) ParseDaclFlags(string raw)
    {
        var i = 0;
        var protectedDacl = false;
        while (i < raw.Length)
        {
            if (i + 1 < raw.Length && ((raw[i] == 'A' && raw[i + 1] is 'I' or 'R')))
                i += 2;
            else if (raw[i] == 'P')
            {
                protectedDacl = true;
                i++;
            }
            else
                return (false, false);
        }
        return (true, protectedDacl);
    }

    // -----------------------------------------------------------------------
    // Win32 Native Handle Security Inspection (zero external NuGet deps)
    // -----------------------------------------------------------------------

    private static string? _cachedCurrentUserSid;

    private static string? GetCurrentUserSidWindows()
    {
        if (_cachedCurrentUserSid is not null) return _cachedCurrentUserSid;
        if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, out var tokenHandle))
            return null;
        try
        {
            GetTokenInformation(tokenHandle, TokenUser, IntPtr.Zero, 0, out var len);
            if (len == 0) return null;
            var buf = Marshal.AllocHGlobal((int)len);
            try
            {
                if (!GetTokenInformation(tokenHandle, TokenUser, buf, len, out _))
                    return null;
                var sidPtr = Marshal.ReadIntPtr(buf);
                if (!ConvertSidToStringSidW(sidPtr, out var strPtr))
                    return null;
                try
                {
                    var sid = Marshal.PtrToStringUni(strPtr);
                    if (!string.IsNullOrEmpty(sid)) _cachedCurrentUserSid = sid.ToUpperInvariant();
                    return _cachedCurrentUserSid;
                }
                finally
                {
                    LocalFree(strPtr);
                }
            }
            finally
            {
                Marshal.FreeHGlobal(buf);
            }
        }
        finally
        {
            CloseHandle(tokenHandle);
        }
    }

    private static bool ValidateHandleSecurityWindows(SafeFileHandle handle)
    {
        var userSid = GetCurrentUserSidWindows();
        if (string.IsNullOrEmpty(userSid)) return false;

        var status = GetSecurityInfo(
            handle,
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
            IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero,
            out var sdPtr);
        if (status != 0 || sdPtr == IntPtr.Zero) return false;
        try
        {
            return ValidateSecurityDescriptorPtr(sdPtr, userSid);
        }
        finally
        {
            LocalFree(sdPtr);
        }
    }

    private static bool ValidateSecurityDescriptorPtr(IntPtr sdPtr, string userSid)
    {
        if (!ConvertSecurityDescriptorToStringSecurityDescriptorW(
            sdPtr,
            SDDL_REVISION_1,
            OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
            out var sddlPtr,
            IntPtr.Zero))
            return false;
        try
        {
            var sddl = Marshal.PtrToStringUni(sddlPtr);
            return !string.IsNullOrEmpty(sddl) && IsPrivateWindowsSddl(sddl, userSid).Ok;
        }
        finally
        {
            LocalFree(sddlPtr);
        }
    }

    private const uint GENERIC_READ = 0x80000000;
    private const uint READ_CONTROL = 0x00020000;
    private const uint FILE_READ_ATTRIBUTES = 0x00000080;
    private const uint FILE_SHARE_READ = 0x00000001;
    private const uint FILE_SHARE_WRITE = 0x00000002;
    private const uint FILE_SHARE_DELETE = 0x00000004;
    private const uint OPEN_EXISTING = 3;
    private const uint FILE_FLAG_BACKUP_SEMANTICS = 0x02000000;
    private const uint FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000;
    private const uint FILE_TYPE_DISK = 1;
    private const uint FILE_ATTRIBUTE_DIRECTORY = 0x10;
    private const uint FILE_ATTRIBUTE_REPARSE_POINT = 0x400;
    private const uint TOKEN_QUERY = 0x0008;
    private const uint TokenUser = 1;
    private const int SE_FILE_OBJECT = 1;
    private const uint OWNER_SECURITY_INFORMATION = 0x00000001;
    private const uint DACL_SECURITY_INFORMATION = 0x00000004;
    private const uint SDDL_REVISION_1 = 1;

    [StructLayout(LayoutKind.Sequential)]
    private struct BY_HANDLE_FILE_INFORMATION
    {
        public uint FileAttributes;
        public uint CreationTimeLow;
        public uint CreationTimeHigh;
        public uint LastAccessTimeLow;
        public uint LastAccessTimeHigh;
        public uint LastWriteTimeLow;
        public uint LastWriteTimeHigh;
        public uint VolumeSerialNumber;
        public uint FileSizeHigh;
        public uint FileSizeLow;
        public uint NumberOfLinks;
        public uint FileIndexHigh;
        public uint FileIndexLow;
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern SafeFileHandle CreateFileW(
        string lpFileName, uint dwDesiredAccess, uint dwShareMode, IntPtr lpSecurityAttributes,
        uint dwCreationDisposition, uint dwFlagsAndAttributes, IntPtr hTemplateFile);

    [DllImport("kernel32.dll")]
    private static extern uint GetFileType(SafeFileHandle hFile);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetFileInformationByHandle(SafeFileHandle hFile, out BY_HANDLE_FILE_INFORMATION lpFileInformation);

    [DllImport("kernel32.dll")]
    private static extern IntPtr GetCurrentProcess();

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool CloseHandle(IntPtr hObject);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern IntPtr LocalFree(IntPtr hMem);

    [DllImport("advapi32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool OpenProcessToken(IntPtr ProcessHandle, uint DesiredAccess, out IntPtr TokenHandle);

    [DllImport("advapi32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetTokenInformation(
        IntPtr TokenHandle, uint TokenInformationClass, IntPtr TokenInformation,
        uint TokenInformationLength, out uint ReturnLength);

    [DllImport("advapi32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool ConvertSidToStringSidW(IntPtr Sid, out IntPtr StringSid);

    [DllImport("advapi32.dll")]
    private static extern uint GetSecurityInfo(
        SafeFileHandle handle, int objectType, uint securityInfo,
        IntPtr ppsidOwner, IntPtr ppsidGroup, IntPtr ppDacl, IntPtr ppSacl, out IntPtr ppSecurityDescriptor);

    [DllImport("advapi32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool ConvertSecurityDescriptorToStringSecurityDescriptorW(
        IntPtr SecurityDescriptor, uint RequestedStringSDRevision, uint SecurityInformation,
        out IntPtr StringSecurityDescriptor, IntPtr StringSecurityDescriptorLen);
}
