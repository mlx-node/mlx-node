using System.Buffers.Text;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using LegatoCore.Remote;

namespace LegatoCore.Model;

[JsonConverter(typeof(LowerCamelEnumConverter<RemoteScope>))]
public enum RemoteScope
{
    /// <summary>The models only. A host calls it "Engine only".</summary>
    Inference,
    /// <summary>Chat, Work and the engine. A host calls it "Full control".</summary>
    Control
}

public static class RemoteScopeExtensions
{
    public static string ToRawValue(this RemoteScope scope) => scope switch
    {
        RemoteScope.Inference => "inference",
        RemoteScope.Control => "control",
        _ => throw new ArgumentOutOfRangeException(nameof(scope), scope, null)
    };

    public static bool TryParse(string? raw, out RemoteScope scope)
    {
        switch (raw)
        {
            case "inference":
                scope = RemoteScope.Inference;
                return true;
            case "control":
                scope = RemoteScope.Control;
                return true;
            default:
                scope = default;
                return false;
        }
    }
}

public enum DeviceKind
{
    Mac,
    RtxSpark,
    DgxSpark,
    Windows,
    Device
}

public static class DeviceKindExtensions
{
    public static string ToRawValue(this DeviceKind kind) => kind switch
    {
        DeviceKind.Mac => "mac",
        DeviceKind.RtxSpark => "rtx-spark",
        DeviceKind.DgxSpark => "dgx-spark",
        DeviceKind.Windows => "windows",
        _ => "device"
    };

    public static DeviceKind FromRawValue(string? raw) => raw switch
    {
        "mac" => DeviceKind.Mac,
        "rtx-spark" => DeviceKind.RtxSpark,
        "dgx-spark" => DeviceKind.DgxSpark,
        "windows" => DeviceKind.Windows,
        _ => DeviceKind.Device
    };

    /// <summary>The kind behind an mDNS <c>hw</c> label.</summary>
    public static string FromBonjourHardwareLabel(string? label) => label switch
    {
        "Mac" => "mac",
        "RTX Spark" => "rtx-spark",
        "DGX Spark" => "dgx-spark",
        "Windows" => "windows",
        _ => "device"
    };
}

/// <summary>The Cloudflare path to a host away from its own network.</summary>
public sealed record RelayConfig(
    [property: JsonPropertyName("url")] string Url,
    [property: JsonPropertyName("accessKey")] string AccessKey);

/// <summary>A paired host, without its token. IHostVault keeps the token and relay key in the secret vault.</summary>
public sealed record PairedHost(
    [property: JsonPropertyName("id")] string Id,
    [property: JsonPropertyName("name")] string Name,
    [property: JsonPropertyName("addresses")] IReadOnlyList<string> Addresses,
    [property: JsonPropertyName("port")] int Port,
    [property: JsonPropertyName("fingerprint")] string Fingerprint,
    [property: JsonPropertyName("identityPublicKeyPem")] string IdentityPublicKeyPem,
    [property: JsonPropertyName("deviceKind")] string? DeviceKind,
    [property: JsonPropertyName("hasRelay")] bool HasRelay,
    [property: JsonPropertyName("pairedAt")] DateTimeOffset PairedAt)
{
    public bool Equals(PairedHost? other)
    {
        if (ReferenceEquals(this, other)) return true;
        if (other is null) return false;
        return Id == other.Id
            && Name == other.Name
            && Addresses.SequenceEqual(other.Addresses)
            && Port == other.Port
            && Fingerprint == other.Fingerprint
            && IdentityPublicKeyPem == other.IdentityPublicKeyPem
            && DeviceKind == other.DeviceKind
            && HasRelay == other.HasRelay
            && PairedAt == other.PairedAt;
    }

    public override int GetHashCode() => HashCode.Combine(Id, Name, Port, Fingerprint, DeviceKind, HasRelay, PairedAt);
}

public sealed record HostSecrets(
    [property: JsonPropertyName("token")] string Token,
    [property: JsonPropertyName("relay")] RelayConfig? Relay = null);

/// <summary>A host that mDNS found on this network.</summary>
public sealed record NearbyHost(
    string Id,
    string Name,
    string? DeviceKind,
    bool CanPair,
    IReadOnlyList<string>? Addresses = null,
    int Port = 0);

public enum LinkPath
{
    Direct,
    Relay
}

public enum LinkProblem
{
    Unreachable,
    HostOffline,
    SharingOff,
    ControlOff,
    NotPaired,
    IdentityChanged
}

public enum EngineOffReason
{
    Stopped,
    Starting,
    Failed,
    Remote
}

public static class EngineOffReasonExtensions
{
    public static EngineOffReason FromRawValue(string? raw) => raw switch
    {
        "starting" => EngineOffReason.Starting,
        "failed" => EngineOffReason.Failed,
        "remote-engine" => EngineOffReason.Remote,
        _ => EngineOffReason.Stopped
    };
}

public enum PairingProblemKind
{
    Unreachable,
    SharingOff,
    EngineOnly,
    Denied,
    Expired,
    Busy,
    CoolDown,
    WrongVerificationCode,
    WrongPin,
    BadPairingCode,
    PairingCodeExpired,
    IdentityMismatch,
    Refused
}

public sealed record PairingProblem(PairingProblemKind Kind, string? Message = null)
{
    public static PairingProblem Unreachable() => new(PairingProblemKind.Unreachable);
    public static PairingProblem SharingOff() => new(PairingProblemKind.SharingOff);
    public static PairingProblem EngineOnly() => new(PairingProblemKind.EngineOnly);
    public static PairingProblem Denied() => new(PairingProblemKind.Denied);
    public static PairingProblem Expired() => new(PairingProblemKind.Expired);
    public static PairingProblem Busy() => new(PairingProblemKind.Busy);
    public static PairingProblem CoolDown() => new(PairingProblemKind.CoolDown);
    public static PairingProblem WrongVerificationCode() => new(PairingProblemKind.WrongVerificationCode);
    public static PairingProblem WrongPin() => new(PairingProblemKind.WrongPin);
    public static PairingProblem BadPairingCode() => new(PairingProblemKind.BadPairingCode);
    public static PairingProblem PairingCodeExpired() => new(PairingProblemKind.PairingCodeExpired);
    public static PairingProblem IdentityMismatch() => new(PairingProblemKind.IdentityMismatch);
    public static PairingProblem Refused(string message) => new(PairingProblemKind.Refused, message);

    public bool NeedsNewCode => Kind is PairingProblemKind.BadPairingCode or PairingProblemKind.PairingCodeExpired;

    public PairingProblemException ToException() => new(this);
}

public sealed class PairingProblemException : Exception
{
    public PairingProblem Problem { get; }
    public PairingProblemException(PairingProblem problem) : base(problem.Message ?? problem.Kind.ToString()) => Problem = problem;
}

/// <summary>
/// A whole pairing code of a host, <c>portato-pair-v1:&lt;base64url JSON&gt;</c>, under the rules of
/// <c>parsePairingCode</c> in <c>packages/desktop/src/remote/store.ts</c>.
/// </summary>
public sealed record PairingCode(
    string HostId,
    string HostName,
    IReadOnlyList<string> Addresses,
    int Port,
    string Fingerprint,
    string ShortCode,
    string Pin,
    RemoteScope Scope,
    DateTimeOffset ExpiresAt,
    RelayConfig? Relay)
{
    public const string Prefix = "portato-pair-v1:";

    public static PairingCode? TryParse(string? text)
    {
        if (string.IsNullOrWhiteSpace(text)) return null;
        var trimmed = text.Trim();
        if (!trimmed.StartsWith(Prefix, StringComparison.Ordinal)) return null;
        var payload = trimmed[Prefix.Length..];
        var payloadBytesCount = Encoding.UTF8.GetByteCount(payload);
        if (payloadBytesCount is < 1 or > 4096) return null;
        if (!HostProof.TryDecodeBase64Url(payload, out var data)) return null;

        try
        {
            using var doc = JsonDocument.Parse(data);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object) return null;

            if (!root.TryGetProperty("version", out var vProp) || vProp.ValueKind != JsonValueKind.Number
                || !vProp.TryGetInt32(out var version) || version != 1)
                return null;

            if (!root.TryGetProperty("hostId", out var idProp) || idProp.ValueKind != JsonValueKind.String) return null;
            var hostId = idProp.GetString()!;
            if (!IsWord(hostId, 128)) return null;

            if (!root.TryGetProperty("hostName", out var nameProp) || nameProp.ValueKind != JsonValueKind.String) return null;
            var hostName = nameProp.GetString()!.Trim();
            if (hostName.Length is < 1 or > 256) return null;

            if (!root.TryGetProperty("addresses", out var addrProp) || addrProp.ValueKind != JsonValueKind.Array) return null;
            var addresses = new List<string>();
            foreach (var entry in addrProp.EnumerateArray())
            {
                if (entry.ValueKind != JsonValueKind.String) return null;
                var addr = entry.GetString()!.Trim();
                if (!IsWord(addr, 255)) return null;
                addresses.Add(addr);
            }
            if (addresses.Count > 32) return null;

            if (!root.TryGetProperty("port", out var portProp) || portProp.ValueKind != JsonValueKind.Number
                || !portProp.TryGetDouble(out var portDouble) || portDouble != Math.Truncate(portDouble)
                || portDouble is < 1 or > 65535)
                return null;
            var port = (int)portDouble;

            if (!root.TryGetProperty("certFingerprint256", out var fpProp) || fpProp.ValueKind != JsonValueKind.String) return null;
            var fingerprint = HostProof.NormalizeFingerprint(fpProp.GetString()!);
            if (fingerprint is null) return null;

            if (!root.TryGetProperty("shortCode", out var codeProp) || codeProp.ValueKind != JsonValueKind.String) return null;
            var rawCode = codeProp.GetString()!;
            if (!rawCode.Contains('-')) return null;
            var shortCode = HostProof.NormalizeShortCode(rawCode);
            if (shortCode is null) return null;

            if (!root.TryGetProperty("pin", out var pinProp) || pinProp.ValueKind != JsonValueKind.String) return null;
            var pin = pinProp.GetString()!;
            if (HostProof.NormalizePin(pin) != pin) return null;

            if (!root.TryGetProperty("scope", out var scopeProp) || scopeProp.ValueKind != JsonValueKind.String
                || !RemoteScopeExtensions.TryParse(scopeProp.GetString(), out var scope))
                return null;

            if (!root.TryGetProperty("expiresAt", out var expProp) || expProp.ValueKind != JsonValueKind.Number
                || !expProp.TryGetDouble(out var expiresMs) || !double.IsFinite(expiresMs) || expiresMs <= 0)
                return null;

            RelayConfig? relay = null;
            if (root.TryGetProperty("relay", out var relayProp))
            {
                relay = RelayAddress.TryParseRoute(relayProp);
                if (relay is null) return null;
            }

            var expiresAt = DateTimeOffset.FromUnixTimeMilliseconds((long)expiresMs);
            return new PairingCode(hostId, hostName, addresses, port, fingerprint, shortCode, pin, scope, expiresAt, relay);
        }
        catch
        {
            return null;
        }
    }

    private static bool IsWord(string text, int max)
    {
        if (text.Length < 1 || text.Length > max) return false;
        foreach (var rune in text.EnumerateRunes())
        {
            if (rune.Value < 0x20 || rune.Value == 0x7F || Rune.IsWhiteSpace(rune))
                return false;
        }
        return true;
    }
}
