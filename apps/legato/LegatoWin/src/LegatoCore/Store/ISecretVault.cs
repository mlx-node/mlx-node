using LegatoCore.Model;

namespace LegatoCore.Store;

/// <summary>
/// Stores API keys and paired-host secrets on this device only (implemented with Windows Credential Manager / DPAPI
/// in LegatoDesk, or in-memory for tests).
/// </summary>
public interface ISecretVault
{
    bool HasKey(Provider provider);
    string? ReadKey(Provider provider);
    bool WriteKey(string key, Provider provider);
    void RemoveKey(Provider provider);

    string? ReadHostSecret(string hostId);
    bool WriteHostSecret(string hostId, string secretJson);
    void RemoveHostSecret(string hostId);

    string? ReadDeviceId();
    bool WriteDeviceId(string deviceId);

    void Reload();
}

/// <summary>In-memory secret vault for previews and unit tests.</summary>
public sealed class MemorySecretVault : ISecretVault
{
    private readonly object _lock = new();
    private readonly Dictionary<Provider, string> _keys = [];
    private readonly Dictionary<string, string> _hostSecrets = new(StringComparer.Ordinal);
    private string? _deviceId;

    public MemorySecretVault(IDictionary<Provider, string>? initialKeys = null)
    {
        if (initialKeys is not null)
        {
            foreach (var (k, v) in initialKeys) _keys[k] = v;
        }
    }

    public bool HasKey(Provider provider)
    {
        lock (_lock) return provider.NeedsKey() && _keys.TryGetValue(provider, out var k) && !string.IsNullOrEmpty(k);
    }

    public string? ReadKey(Provider provider)
    {
        lock (_lock) return _keys.TryGetValue(provider, out var k) ? k : null;
    }

    public bool WriteKey(string key, Provider provider)
    {
        if (string.IsNullOrEmpty(key)) return false;
        lock (_lock) _keys[provider] = key;
        return true;
    }

    public void RemoveKey(Provider provider)
    {
        lock (_lock) _keys.Remove(provider);
    }

    public string? ReadHostSecret(string hostId)
    {
        lock (_lock) return _hostSecrets.TryGetValue(hostId, out var s) ? s : null;
    }

    public bool WriteHostSecret(string hostId, string secretJson)
    {
        lock (_lock) _hostSecrets[hostId] = secretJson;
        return true;
    }

    public void RemoveHostSecret(string hostId)
    {
        lock (_lock) _hostSecrets.Remove(hostId);
    }

    public string? ReadDeviceId()
    {
        lock (_lock) return _deviceId;
    }

    public bool WriteDeviceId(string deviceId)
    {
        lock (_lock) _deviceId = deviceId;
        return true;
    }

    public void Reload() { }
}
