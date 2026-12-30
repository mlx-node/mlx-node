using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using LegatoCore.Model;
using LegatoCore.Remote;

namespace LegatoCore.Store;

/// <summary>Manages paired Portato hosts (metadata in JSON, tokens/relay keys in ISecretVault).</summary>
public interface IHostVault
{
    IReadOnlyList<PairedHost> Hosts { get; }
    string DeviceId { get; }
    string SystemName { get; }
    string OwnName { get; set; }
    string DeviceName { get; }

    event Action? Changed;

    bool HasToken(string hostId);
    HostSecrets? ReadSecrets(string hostId);
    bool Save(PairedHost host, HostSecrets secrets);
    void Forget(string hostId);
    void Reload();
    RemoteHostEngine CreateEngine(PairedHost host);
}

/// <summary>
/// Persists paired host metadata atomically in <c>%LOCALAPPDATA%\Legato\hosts.json</c> (or in-memory when path is null),
/// while storing tokens and relay keys in <see cref="ISecretVault"/>.
/// </summary>
public sealed class HostVault : IHostVault
{
    private sealed record PersistedHosts(
        [property: JsonPropertyName("deviceId")] string? DeviceId,
        [property: JsonPropertyName("deviceName")] string? DeviceName,
        [property: JsonPropertyName("hosts")] List<PairedHost>? Hosts);

    private readonly object _lock = new();
    private readonly string? _filePath;
    private readonly ISecretVault _secrets;
    private readonly List<PairedHost> _hosts = [];
    private string _ownName = "";

    public string DeviceId { get; }
    public string SystemName { get; }

    public string OwnName
    {
        get { lock (_lock) return _ownName; }
        set
        {
            lock (_lock)
            {
                if (_ownName == value) return;
                _ownName = value;
                PersistLocked();
            }
            Changed?.Invoke();
        }
    }

    public string DeviceName => CleanDeviceName(string.IsNullOrWhiteSpace(OwnName) ? SystemName : OwnName);

    public IReadOnlyList<PairedHost> Hosts
    {
        get { lock (_lock) return _hosts.ToArray(); }
    }

    public event Action? Changed;

    public HostVault(ISecretVault secrets, string? filePath = null, string? systemName = null)
    {
        _secrets = secrets;
        _filePath = filePath;
        SystemName = string.IsNullOrWhiteSpace(systemName)
            ? $"{Environment.MachineName} (Legato)"
            : systemName;

        var loaded = ReadFile(filePath);
        _ownName = loaded?.DeviceName ?? "";
        if (loaded?.Hosts is not null) _hosts.AddRange(loaded.Hosts);

        var knownId = _secrets.ReadDeviceId()
            ?? (HostProof.IsHostId(loaded?.DeviceId) ? loaded!.DeviceId! : null)
            ?? HostProof.RandomHex(16);
        DeviceId = knownId;
        _secrets.WriteDeviceId(DeviceId);
    }

    public static HostVault Shared(ISecretVault secrets, string? directory = null)
    {
        var dir = directory ?? SettingsStore.DefaultDirectory();
        Directory.CreateDirectory(dir);
        return new HostVault(secrets, Path.Combine(dir, "hosts.json"));
    }

    public static HostVault Memory(ISecretVault? secrets = null) =>
        new(secrets ?? new MemorySecretVault(), filePath: null, systemName: "Windows PC (Legato)");

    public bool HasToken(string hostId) => ReadSecrets(hostId) is not null;

    public HostSecrets? ReadSecrets(string hostId)
    {
        var raw = _secrets.ReadHostSecret(hostId);
        if (string.IsNullOrEmpty(raw)) return null;
        try
        {
            return JsonSerializer.Deserialize<HostSecrets>(raw);
        }
        catch
        {
            return null;
        }
    }

    public bool Save(PairedHost host, HostSecrets secrets)
    {
        var json = JsonSerializer.Serialize(secrets);
        if (!_secrets.WriteHostSecret(host.Id, json)) return false;

        lock (_lock)
        {
            var idx = _hosts.FindIndex(h => h.Id == host.Id);
            if (idx >= 0) _hosts[idx] = host;
            else _hosts.Add(host);
            PersistLocked();
        }
        Changed?.Invoke();
        return true;
    }

    public void Forget(string hostId)
    {
        _secrets.RemoveHostSecret(hostId);
        lock (_lock)
        {
            _hosts.RemoveAll(h => h.Id == hostId);
            PersistLocked();
        }
        Changed?.Invoke();
    }

    public void Reload()
    {
        _secrets.Reload();
        var loaded = ReadFile(_filePath);
        if (loaded is null) return;

        var changed = false;
        lock (_lock)
        {
            var nextHosts = loaded.Hosts ?? [];
            if (!_hosts.SequenceEqual(nextHosts))
            {
                _hosts.Clear();
                _hosts.AddRange(nextHosts);
                changed = true;
            }
            var nextName = loaded.DeviceName ?? "";
            if (_ownName != nextName)
            {
                _ownName = nextName;
                changed = true;
            }
        }
        if (changed) Changed?.Invoke();
    }

    public RemoteHostEngine CreateEngine(PairedHost host) =>
        new(
            host: host,
            readSecrets: () => ReadSecrets(host.Id),
            deviceName: () => DeviceName,
            deviceId: DeviceId,
            onPingLearned: (name, kind, relay, relayCleared) => UpdateFromPing(host.Id, name, kind, relay, relayCleared));

    private void UpdateFromPing(string hostId, string name, string? deviceKind, RelayConfig? relay, bool relayCleared)
    {
        var changed = false;
        lock (_lock)
        {
            var idx = _hosts.FindIndex(h => h.Id == hostId);
            if (idx < 0) return;
            var current = _hosts[idx];
            var next = current with
            {
                Name = name,
                DeviceKind = deviceKind ?? current.DeviceKind
            };

            if (relay is not null || relayCleared)
            {
                var known = ReadSecrets(hostId);
                if (known is not null)
                {
                    var updated = known with { Relay = relayCleared ? null : relay };
                    if (updated != known && _secrets.WriteHostSecret(hostId, JsonSerializer.Serialize(updated)))
                    {
                        next = next with { HasRelay = updated.Relay is not null };
                    }
                }
            }

            if (next != current)
            {
                _hosts[idx] = next;
                PersistLocked();
                changed = true;
            }
        }
        if (changed) Changed?.Invoke();
    }

    private void PersistLocked()
    {
        if (_filePath is null) return;
        try
        {
            var payload = new PersistedHosts(DeviceId, _ownName, _hosts);
            var bytes = JsonSerializer.SerializeToUtf8Bytes(payload, SettingsStore.JsonOptions);
            SettingsStore.WriteAtomic(_filePath, bytes);
        }
        catch
        {
            // Ignore transient disk write errors
        }
    }

    private static PersistedHosts? ReadFile(string? path)
    {
        if (path is null || !File.Exists(path)) return null;
        try
        {
            var bytes = File.ReadAllBytes(path);
            return JsonSerializer.Deserialize<PersistedHosts>(bytes, SettingsStore.JsonOptions);
        }
        catch
        {
            return null;
        }
    }

    private static string CleanDeviceName(string name)
    {
        var sb = new StringBuilder(name.Length);
        foreach (var rune in name.EnumerateRunes())
        {
            if (rune.Value >= 0x20 && rune.Value != 0x7F) sb.Append(rune.ToString());
        }
        var plain = sb.ToString().Trim();
        if (plain.Length > 128) plain = plain[..128];
        return string.IsNullOrEmpty(plain) ? "Windows PC" : plain;
    }
}
