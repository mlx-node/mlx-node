using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using LegatoCore.Model;
using LegatoCore.Store;
using LegatoDesk.Native;

namespace LegatoDesk;

/// <summary>
/// Persists API keys, paired-host secrets, and device ID in Windows Credential Manager
/// (per-user encrypted automatically via Windows DPAPI).
/// </summary>
public sealed class WindowsCredentialVault : ISecretVault
{
    public const string TargetPrefix = "Legato:ai.mlxnode.legato/";

    private readonly object _lock = new();
    private readonly Dictionary<string, string?> _cache = new(StringComparer.Ordinal);
    private readonly string _prefix;

    public WindowsCredentialVault(string prefix = TargetPrefix)
    {
        _prefix = prefix;
    }

    public bool HasKey(Provider provider)
    {
        if (!provider.NeedsKey()) return false;
        return !string.IsNullOrEmpty(ReadKey(provider));
    }

    public string? ReadKey(Provider provider) =>
        ReadSecret(KeyTarget(provider));

    public bool WriteKey(string key, Provider provider)
    {
        if (string.IsNullOrEmpty(key)) return false;
        return WriteSecret(KeyTarget(provider), key, provider.ToRawValue());
    }

    public void RemoveKey(Provider provider) =>
        DeleteSecret(KeyTarget(provider));

    public string? ReadHostSecret(string hostId) =>
        string.IsNullOrWhiteSpace(hostId) ? null : ReadSecret(HostTarget(hostId));

    public bool WriteHostSecret(string hostId, string secretJson)
    {
        if (string.IsNullOrWhiteSpace(hostId) || string.IsNullOrEmpty(secretJson)) return false;
        return WriteSecret(HostTarget(hostId), secretJson, hostId);
    }

    public void RemoveHostSecret(string hostId)
    {
        if (!string.IsNullOrWhiteSpace(hostId)) DeleteSecret(HostTarget(hostId));
    }

    public string? ReadDeviceId() =>
        ReadSecret(DeviceIdTarget());

    public bool WriteDeviceId(string deviceId)
    {
        if (string.IsNullOrWhiteSpace(deviceId)) return false;
        return WriteSecret(DeviceIdTarget(), deviceId, "device-id");
    }

    public void Reload()
    {
        lock (_lock) _cache.Clear();
    }

    private string KeyTarget(Provider provider) => $"{_prefix}key/{provider.ToRawValue()}";
    private string HostTarget(string hostId) => $"{_prefix}host/{hostId}";
    private string DeviceIdTarget() => $"{_prefix}device-id";

    private string? ReadSecret(string target)
    {
        lock (_lock)
        {
            if (_cache.TryGetValue(target, out var cached))
                return cached;

            var value = ReadFromWindowsVault(target);
            _cache[target] = value;
            return value;
        }
    }

    private bool WriteSecret(string target, string value, string userName)
    {
        lock (_lock)
        {
            if (!WriteToWindowsVault(target, value, userName))
                return false;
            _cache[target] = value;
            return true;
        }
    }

    private void DeleteSecret(string target)
    {
        lock (_lock)
        {
            Win32.CredDeleteW(target, Win32.CRED_TYPE_GENERIC, 0);
            _cache[target] = null;
        }
    }

    private static string? ReadFromWindowsVault(string target)
    {
        if (!Win32.CredReadW(target, Win32.CRED_TYPE_GENERIC, 0, out var credPtr) || credPtr == 0)
            return null;

        byte[]? bytes = null;
        try
        {
            var cred = Marshal.PtrToStructure<Win32.CREDENTIALW>(credPtr);
            if (cred.CredentialBlob == 0 || cred.CredentialBlobSize == 0)
                return null;

            bytes = new byte[cred.CredentialBlobSize];
            Marshal.Copy(cred.CredentialBlob, bytes, 0, (int)cred.CredentialBlobSize);
            return Encoding.UTF8.GetString(bytes);
        }
        finally
        {
            if (bytes is not null)
                CryptographicOperations.ZeroMemory(bytes);
            Win32.CredFree(credPtr);
        }
    }

    private static bool WriteToWindowsVault(string target, string secret, string userName)
    {
        var secretBytes = Encoding.UTF8.GetBytes(secret);
        IntPtr targetPtr = IntPtr.Zero;
        IntPtr userPtr = IntPtr.Zero;
        IntPtr blobPtr = IntPtr.Zero;

        try
        {
            targetPtr = Marshal.StringToCoTaskMemUni(target);
            userPtr = Marshal.StringToCoTaskMemUni(userName);
            blobPtr = secretBytes.Length > 0 ? Marshal.AllocCoTaskMem(secretBytes.Length) : IntPtr.Zero;

            if (blobPtr != IntPtr.Zero)
                Marshal.Copy(secretBytes, 0, blobPtr, secretBytes.Length);

            var cred = new Win32.CREDENTIALW
            {
                Flags = 0,
                Type = Win32.CRED_TYPE_GENERIC,
                TargetName = targetPtr,
                Comment = 0,
                CredentialBlobSize = (uint)secretBytes.Length,
                CredentialBlob = blobPtr,
                Persist = Win32.CRED_PERSIST_LOCAL_MACHINE,
                AttributeCount = 0,
                Attributes = 0,
                TargetAlias = 0,
                UserName = userPtr
            };

            return Win32.CredWriteW(ref cred, 0);
        }
        finally
        {
            if (blobPtr != IntPtr.Zero)
            {
                // Zero unmanaged secret memory before freeing.
                unsafe
                {
                    CryptographicOperations.ZeroMemory(new Span<byte>((void*)blobPtr, secretBytes.Length));
                }
                Marshal.FreeCoTaskMem(blobPtr);
            }
            if (targetPtr != IntPtr.Zero)
                Marshal.FreeCoTaskMem(targetPtr);
            if (userPtr != IntPtr.Zero)
                Marshal.FreeCoTaskMem(userPtr);

            CryptographicOperations.ZeroMemory(secretBytes);
        }
    }
}
