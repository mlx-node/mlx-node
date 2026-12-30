using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
using System.Text;
using LegatoDesk.Native;
using Windows.Graphics.Imaging;
using Windows.Storage.Streams;

namespace LegatoDesk;

/// <summary>
/// Enumerates running desktop apps and installed Start Menu apps on Windows, deduplicates by executable ID,
/// excludes Legato itself, and extracts icons as BGRA + PNG bytes.
/// </summary>
public sealed class AppListService : IAppListService
{
    private static readonly HashSet<string> IgnoredExecutables = new(StringComparer.OrdinalIgnoreCase)
    {
        "applicationframehost.exe",
        "shellexperiencehost.exe",
        "startmenuexperiencehost.exe",
        "searchhost.exe",
        "textinputhost.exe",
        "lockapp.exe",
        "systemsettings.exe",
        "explorer.exe",
        "unins000.exe",
        "uninstall.exe",
        "update.exe",
        "msiexec.exe",
        "cmd.exe",
        "conhost.exe",
        "rundll32.exe"
    };

    private readonly int _ownPid = Environment.ProcessId;
    private readonly string _ownExeId = NormalizeAppId(Environment.ProcessPath ?? "legato.exe");

    public Task<IReadOnlyList<InstalledAppInfo>> GetRunningAppsAsync(CancellationToken cancellationToken = default) =>
        Task.Run(() => (IReadOnlyList<InstalledAppInfo>)EnumerateRunningApps(cancellationToken), cancellationToken);

    public Task<IReadOnlyList<InstalledAppInfo>> GetInstalledAppsAsync(CancellationToken cancellationToken = default) =>
        RunOnStaAsync(() => (IReadOnlyList<InstalledAppInfo>)EnumerateStartMenuApps(cancellationToken), cancellationToken);

    public async Task<IReadOnlyList<InstalledAppInfo>> GetAllAppsAsync(CancellationToken cancellationToken = default)
    {
        var runningTask = GetRunningAppsAsync(cancellationToken);
        var installedTask = GetInstalledAppsAsync(cancellationToken);
        await Task.WhenAll(runningTask, installedTask).ConfigureAwait(false);

        var merged = new Dictionary<string, InstalledAppInfo>(StringComparer.OrdinalIgnoreCase);
        foreach (var app in runningTask.Result)
            merged[app.Id] = app;

        foreach (var app in installedTask.Result)
        {
            if (!merged.ContainsKey(app.Id))
                merged[app.Id] = app;
        }

        return merged.Values
            .OrderByDescending(a => a.IsRunning)
            .ThenBy(a => a.Name, StringComparer.CurrentCultureIgnoreCase)
            .ToArray();
    }

    public async Task<AppIcon?> ExtractIconAsync(string executablePath, int size = 32, CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(executablePath) || !File.Exists(executablePath))
            return null;

        size = Math.Clamp(size, 16, 128);
        var bgra = await Task.Run(() => ExtractIconBgra(executablePath, size), cancellationToken).ConfigureAwait(false);
        if (bgra is null) return null;

        var png = await EncodePngAsync(bgra, size, size).ConfigureAwait(false);
        return new AppIcon(bgra, png, size, size);
    }

    public static string NormalizeAppId(string executablePathOrId)
    {
        var fileName = Path.GetFileName(executablePathOrId.Trim());
        return string.IsNullOrEmpty(fileName)
            ? executablePathOrId.Trim().ToLowerInvariant()
            : fileName.ToLowerInvariant();
    }

    public static string GetFriendlyAppName(string executablePath, string? fallbackTitle = null)
    {
        try
        {
            if (File.Exists(executablePath))
            {
                var info = FileVersionInfo.GetVersionInfo(executablePath);
                if (!string.IsNullOrWhiteSpace(info.FileDescription))
                    return info.FileDescription.Trim();
                if (!string.IsNullOrWhiteSpace(info.ProductName))
                    return info.ProductName.Trim();
            }
        }
        catch
        {
            // Ignore unreadable version info.
        }

        if (!string.IsNullOrWhiteSpace(fallbackTitle))
            return fallbackTitle.Trim();

        return Path.GetFileNameWithoutExtension(executablePath);
    }

    private List<InstalledAppInfo> EnumerateRunningApps(CancellationToken ct)
    {
        var byId = new Dictionary<string, InstalledAppInfo>(StringComparer.OrdinalIgnoreCase);

        Win32.EnumWindows((hwnd, _) =>
        {
            if (ct.IsCancellationRequested) return false;
            if (!IsUserFacingTopLevelWindow(hwnd)) return true;

            Win32.GetWindowThreadProcessId(hwnd, out var pid);
            if (pid == 0 || (int)pid == _ownPid) return true;

            var exePath = Win32.GetProcessExecutablePath((int)pid);
            if (string.IsNullOrWhiteSpace(exePath)) return true;

            var id = NormalizeAppId(exePath);
            if (id == _ownExeId || id == "legatowin.exe" || id == "legato.exe" || IgnoredExecutables.Contains(id))
                return true;

            if (!byId.ContainsKey(id))
            {
                var name = GetFriendlyAppName(exePath, Win32.GetWindowTitle(hwnd));
                byId[id] = new InstalledAppInfo(id, name, exePath, IsRunning: true);
            }
            return true;
        }, 0);

        return byId.Values
            .OrderBy(a => a.Name, StringComparer.CurrentCultureIgnoreCase)
            .ToList();
    }

    private static bool IsUserFacingTopLevelWindow(nint hwnd)
    {
        if (!Win32.IsWindowVisible(hwnd)) return false;

        // Skip cloaked UWP/background windows.
        if (Win32.DwmGetWindowAttribute(hwnd, Win32.DWMWA_CLOAKED, out var cloaked, sizeof(uint)) == 0 && cloaked != 0)
            return false;

        var exStyle = Win32.GetWindowLongPtrW(hwnd, Win32.GWL_EXSTYLE).ToInt64();
        if ((exStyle & Win32.WS_EX_TOOLWINDOW) != 0 && (exStyle & Win32.WS_EX_APPWINDOW) == 0)
            return false;

        if (Win32.GetWindow(hwnd, Win32.GW_OWNER) != 0 && (exStyle & Win32.WS_EX_APPWINDOW) == 0)
            return false;

        return Win32.GetWindowTextLengthW(hwnd) > 0;
    }

    private List<InstalledAppInfo> EnumerateStartMenuApps(CancellationToken ct)
    {
        var byId = new Dictionary<string, InstalledAppInfo>(StringComparer.OrdinalIgnoreCase);

        var roots = new[]
        {
            Environment.GetFolderPath(Environment.SpecialFolder.StartMenu),
            Environment.GetFolderPath(Environment.SpecialFolder.CommonStartMenu)
        };

        foreach (var root in roots)
        {
            if (string.IsNullOrWhiteSpace(root)) continue;
            var programsDir = Path.Combine(root, "Programs");
            if (!Directory.Exists(programsDir)) continue;

            IEnumerable<string> links;
            try
            {
                links = Directory.EnumerateFiles(programsDir, "*.lnk", SearchOption.AllDirectories);
            }
            catch
            {
                continue;
            }

            foreach (var lnkPath in links)
            {
                if (ct.IsCancellationRequested) break;
                var linkName = Path.GetFileNameWithoutExtension(lnkPath);
                if (linkName.Contains("uninstall", StringComparison.OrdinalIgnoreCase)) continue;

                var target = ResolveShortcutTarget(lnkPath);
                if (string.IsNullOrWhiteSpace(target)
                    || !target.EndsWith(".exe", StringComparison.OrdinalIgnoreCase)
                    || !File.Exists(target))
                    continue;

                var id = NormalizeAppId(target);
                if (id == _ownExeId || id == "legatowin.exe" || id == "legato.exe" || IgnoredExecutables.Contains(id))
                    continue;

                if (!byId.ContainsKey(id))
                {
                    var name = GetFriendlyAppName(target, linkName);
                    byId[id] = new InstalledAppInfo(id, name, target, IsRunning: false);
                }
            }
        }

        return byId.Values
            .OrderBy(a => a.Name, StringComparer.CurrentCultureIgnoreCase)
            .ToList();
    }

    private static string? ResolveShortcutTarget(string lnkPath)
    {
        IShellLinkW? link = null;
        try
        {
            link = (IShellLinkW)new ShellLinkClass();
            if (link is IPersistFile persist)
            {
                persist.Load(lnkPath, 0);
                var sb = new StringBuilder(1024);
                link.GetPath(sb, sb.Capacity, 0, 0);
                var path = sb.ToString();
                return string.IsNullOrWhiteSpace(path) ? null : Environment.ExpandEnvironmentVariables(path);
            }
        }
        catch
        {
            // Ignore broken shortcuts.
        }
        finally
        {
            ComHelpers.SafeRelease(link);
        }
        return null;
    }

    private static byte[]? ExtractIconBgra(string executablePath, int size)
    {
        nint hIcon = 0;
        try
        {
            var shfi = new Win32.SHFILEINFOW();
            var flags = Win32.SHGFI_ICON | (size <= 20 ? Win32.SHGFI_SMALLICON : Win32.SHGFI_LARGEICON);
            var res = Win32.SHGetFileInfoW(executablePath, 0, ref shfi, (uint)Marshal.SizeOf<Win32.SHFILEINFOW>(), flags);
            if (res != 0 && shfi.hIcon != 0)
            {
                hIcon = shfi.hIcon;
            }
            else
            {
                var large = new nint[1];
                var small = new nint[1];
                var count = Win32.ExtractIconExW(executablePath, 0, large, small, 1);
                if (count > 0)
                {
                    if (size <= 20 && small[0] != 0)
                    {
                        hIcon = small[0];
                        if (large[0] != 0) Win32.DestroyIcon(large[0]);
                    }
                    else
                    {
                        hIcon = large[0] != 0 ? large[0] : small[0];
                        if (large[0] != 0 && small[0] != 0) Win32.DestroyIcon(small[0]);
                    }
                }
            }

            if (hIcon == 0) return null;
            return RenderIconToBgra(hIcon, size);
        }
        catch
        {
            return null;
        }
        finally
        {
            if (hIcon != 0) Win32.DestroyIcon(hIcon);
        }
    }

    private static byte[]? RenderIconToBgra(nint hIcon, int size)
    {
        var screenDc = Win32.GetDC(0);
        if (screenDc == 0) return null;
        nint memDc = 0;
        nint dib = 0;
        nint oldObj = 0;

        try
        {
            memDc = Win32.CreateCompatibleDC(screenDc);
            if (memDc == 0) return null;

            var bmi = new Win32.BITMAPINFO
            {
                bmiHeader = new Win32.BITMAPINFOHEADER
                {
                    biSize = (uint)Marshal.SizeOf<Win32.BITMAPINFOHEADER>(),
                    biWidth = size,
                    biHeight = -size, // top-down DIB
                    biPlanes = 1,
                    biBitCount = 32,
                    biCompression = Win32.BI_RGB
                }
            };

            dib = Win32.CreateDIBSection(memDc, ref bmi, Win32.DIB_RGB_COLORS, out var bitsPtr, 0, 0);
            if (dib == 0 || bitsPtr == 0) return null;

            oldObj = Win32.SelectObject(memDc, dib);
            var byteCount = size * size * 4;
            var pixels = new byte[byteCount];
            Marshal.Copy(pixels, 0, bitsPtr, byteCount); // clear to transparent black

            if (!Win32.DrawIconEx(memDc, 0, 0, hIcon, size, size, 0, 0, Win32.DI_NORMAL))
                return null;

            Marshal.Copy(bitsPtr, pixels, 0, byteCount);
            return pixels;
        }
        finally
        {
            if (oldObj != 0 && memDc != 0) Win32.SelectObject(memDc, oldObj);
            if (dib != 0) Win32.DeleteObject(dib);
            if (memDc != 0) Win32.DeleteDC(memDc);
            Win32.ReleaseDC(0, screenDc);
        }
    }

    private static async Task<byte[]> EncodePngAsync(byte[] bgraPixels, int width, int height)
    {
        using var stream = new InMemoryRandomAccessStream();
        var encoder = await BitmapEncoder.CreateAsync(BitmapEncoder.PngEncoderId, stream);
        encoder.SetPixelData(
            BitmapPixelFormat.Bgra8,
            BitmapAlphaMode.Straight,
            (uint)width,
            (uint)height,
            96.0,
            96.0,
            bgraPixels);
        await encoder.FlushAsync();

        stream.Seek(0);
        var bytes = new byte[stream.Size];
        using var reader = new DataReader(stream.GetInputStreamAt(0));
        await reader.LoadAsync((uint)bytes.Length);
        reader.ReadBytes(bytes);
        return bytes;
    }

    private static Task<T> RunOnStaAsync<T>(Func<T> work, CancellationToken ct)
    {
        var tcs = new TaskCompletionSource<T>(TaskCreationOptions.RunContinuationsAsynchronously);
        var thread = new Thread(() =>
        {
            try
            {
                ct.ThrowIfCancellationRequested();
                tcs.TrySetResult(work());
            }
            catch (OperationCanceledException)
            {
                tcs.TrySetCanceled(ct);
            }
            catch (Exception ex)
            {
                tcs.TrySetException(ex);
            }
        })
        {
            IsBackground = true,
            Name = "LegatoDesk.AppListSTA"
        };
        thread.SetApartmentState(ApartmentState.STA);
        thread.Start();
        return tcs.Task;
    }
}
