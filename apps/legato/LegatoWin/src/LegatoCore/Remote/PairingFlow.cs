using System.Text.Json.Nodes;
using LegatoCore.Model;
using LegatoCore.Store;

namespace LegatoCore.Remote;

/// <summary>Verified host identity parsed from GET /remote/info.</summary>
public sealed record RemoteHostIdentity(
    string Id,
    string Name,
    string Fingerprint,
    string PublicKeyPem,
    IReadOnlySet<RemoteScope> Scopes,
    bool IsPairingOpen)
{
    public const string InfoPath = "/remote/info";
    public const int MaxInfoBytes = 64 * 1024;

    public static RemoteHostIdentity? TryParse(JsonNode? json, string? leafFingerprint)
    {
        if (json is not JsonObject obj) return null;
        if (TryGetInt(obj, "version") != 1) return null;
        if (TryGetString(obj, "pqGroup") != HostProof.PqGroup) return null;
        if (TryVerifyProof(obj, leafFingerprint) is not { } proof) return null;
        if (TryGetBool(obj, "pairingOpen") is not { } isOpen) return null;

        var scopes = new HashSet<RemoteScope>();
        if (obj.TryGetPropertyValue("capabilities", out var capsNode) && capsNode is not null)
        {
            if (capsNode is not JsonArray caps) return null;
            foreach (var cap in caps)
            {
                if (cap is not JsonValue cv || !cv.TryGetValue<string>(out var raw)) return null;
                if (RemoteScopeExtensions.TryParse(raw, out var scope)) scopes.Add(scope);
            }
        }
        return new RemoteHostIdentity(proof.Id, proof.Name, proof.Fingerprint, proof.Pem, scopes, isOpen);
    }

    public readonly record struct VerifiedProof(string Id, string Name, string Fingerprint, string Pem);

    public static VerifiedProof? TryVerifyProof(JsonNode? json, string? leafFingerprint)
    {
        if (json is not JsonObject obj || string.IsNullOrEmpty(leafFingerprint)) return null;
        var id = TryGetString(obj, "hostId");
        var name = TryGetString(obj, "name");
        var pem = TryGetString(obj, "identityPubKeyPem");
        var sig = TryGetString(obj, "certBindingSignature");
        var code = TryGetString(obj, "shortCode");
        var fp = HostProof.NormalizeFingerprint(TryGetString(obj, "certFingerprint256"));

        if (string.IsNullOrEmpty(id) || string.IsNullOrEmpty(name) || string.IsNullOrEmpty(pem)
            || string.IsNullOrEmpty(sig) || string.IsNullOrEmpty(code) || fp is null)
            return null;

        if (!HostProof.FingerprintsEqual(fp, leafFingerprint)) return null;
        if (!HostProof.VerifyCertBinding(id, fp, pem, sig)) return null;
        if (HostProof.NormalizeShortCode(code) != HostProof.FormatShortCode(id, fp)) return null;

        return new VerifiedProof(id, name, fp, pem);
    }

    internal static string? TryGetString(JsonObject obj, string key) =>
        obj.TryGetPropertyValue(key, out var node) && node is JsonValue val && val.TryGetValue<string>(out var s)
            ? s
            : null;

    internal static int? TryGetInt(JsonObject obj, string key) =>
        obj.TryGetPropertyValue(key, out var node) && node is JsonValue val && val.TryGetValue<int>(out var n)
            ? n
            : null;

    internal static bool? TryGetBool(JsonObject obj, string key) =>
        obj.TryGetPropertyValue(key, out var node) && node is JsonValue val && val.TryGetValue<bool>(out var b)
            ? b
            : null;

    internal static double? TryGetDouble(JsonObject obj, string key)
    {
        if (!obj.TryGetPropertyValue(key, out var node) || node is not JsonValue val) return null;
        if (val.TryGetValue<double>(out var d)) return d;
        if (val.TryGetValue<long>(out var l)) return l;
        if (val.TryGetValue<int>(out var i)) return i;
        return null;
    }
}

public enum PairingStageKind
{
    Find,
    Wait,
    Ask,
    Codes,
    Checking,
    Paired,
    Failed
}

public sealed record PairingStage(
    PairingStageKind Kind,
    string? HostName = null,
    DateTimeOffset? Until = null,
    PairingProblem? Problem = null,
    PairedHost? PairedHost = null)
{
    public static PairingStage Find() => new(PairingStageKind.Find);
    public static PairingStage Wait(string name) => new(PairingStageKind.Wait, HostName: name);
    public static PairingStage Ask(string name, DateTimeOffset until) => new(PairingStageKind.Ask, HostName: name, Until: until);
    public static PairingStage Codes(string name, DateTimeOffset? until = null, PairingProblem? problem = null) =>
        new(PairingStageKind.Codes, HostName: name, Until: until, Problem: problem);
    public static PairingStage Checking(string name) => new(PairingStageKind.Checking, HostName: name);
    public static PairingStage Paired(PairedHost host) => new(PairingStageKind.Paired, PairedHost: host);
    public static PairingStage Failed(PairingProblem problem) => new(PairingStageKind.Failed, Problem: problem);
}

/// <summary>Injectable transport seam for PairingFlow (for live PQ-TLS or unit tests).</summary>
public interface IPairingTransport
{
    Task<PinnedHttpResponse> SendAsync(
        PairingTarget target,
        string method,
        string path,
        IReadOnlyList<(string Name, string Value)>? headers,
        JsonNode? body,
        string? pinnedFingerprint,
        TimeSpan limit,
        CancellationToken cancellationToken);
}

public sealed record PairingTarget(
    string? ServiceHostId = null,
    IReadOnlyList<string>? Addresses = null,
    int Port = 0,
    RelayConfig? Relay = null);

public sealed class NetworkPairingTransport : IPairingTransport
{
    private static readonly TimeSpan DialLimit = TimeSpan.FromSeconds(10);

    public async Task<PinnedHttpResponse> SendAsync(
        PairingTarget target,
        string method,
        string path,
        IReadOnlyList<(string Name, string Value)>? headers,
        JsonNode? body,
        string? pinnedFingerprint,
        TimeSpan limit,
        CancellationToken cancellationToken)
    {
        var addresses = new List<string>(target.Addresses ?? []);
        var port = target.Port;

        if (addresses.Count == 0 && target.ServiceHostId is not null)
        {
            var found = await MdnsBrowser.FindAsync(target.ServiceHostId, TimeSpan.FromSeconds(5), cancellationToken);
            if (found?.Addresses is { Count: > 0 } && found.Port > 0)
            {
                addresses.AddRange(found.Addresses);
                port = found.Port;
            }
        }

        PinnedTlsTransport.TlsConnection? conn = null;
        foreach (var addr in addresses)
        {
            try
            {
                conn = await PinnedTlsTransport.ConnectDirectAsync(addr, port, pinnedFingerprint, DialLimit, cancellationToken);
                break;
            }
            catch (HostEngineException hex) when (hex.LinkProblem == LinkProblem.IdentityChanged)
            {
                throw PairingProblem.IdentityMismatch().ToException();
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                throw;
            }
            catch
            {
                // Try next address
            }
        }

        if (conn is null && target.Relay is not null)
        {
            try
            {
                conn = await PinnedTlsTransport.ConnectRelayAsync(target.Relay, pinnedFingerprint, DialLimit, cancellationToken);
            }
            catch (HostEngineException hex) when (hex.LinkProblem == LinkProblem.IdentityChanged)
            {
                throw PairingProblem.IdentityMismatch().ToException();
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                throw;
            }
            catch
            {
                throw PairingProblem.Unreachable().ToException();
            }
        }

        if (conn is null) throw PairingProblem.Unreachable().ToException();

        using (conn)
        {
            return await PinnedTlsTransport.SendSingleAsync(
                conn, method, path, headers, body, RemoteHostIdentity.MaxInfoBytes, limit, cancellationToken);
        }
    }
}

/// <summary>
/// Full 6-stage Portato pairing state machine (<c>Find → Wait → Ask → Codes → Paired / Failed</c>)
/// implementing <c>GET /remote/info</c>, <c>POST/GET/DELETE /remote/pair/request</c>,
/// <c>POST /remote/pair</c> (HMAC-SHA256 pinProof, <c>scope: "inference"</c>), <c>DELETE /remote/pair</c>, and <c>GET /remote/ping</c>.
/// </summary>
public sealed class PairingFlow : IDisposable
{
    private const string RequestPath = "/remote/pair/request";
    private const string PairPath = "/remote/pair";
    private const string PairRequestSecretHeader = "x-portato-pair-request";
    private static readonly TimeSpan AnswerLimit = TimeSpan.FromSeconds(5);
    private const int PollSeconds = 25;
    private const int MaxPollFailures = 3;

    private sealed class Session
    {
        public required RemoteHostIdentity Identity { get; init; }
        public required PairingTarget Target { get; set; }
        public string? ConnectedAddress { get; set; }
        public int? ConnectedPort { get; set; }
        public string? Secret { get; set; }
        public bool IsOver { get; set; }
    }

    private readonly IHostVault _vault;
    private readonly RemoteScope _scope;
    private readonly string _deviceKind;
    private readonly IPairingTransport _transport;
    private Session? _session;
    private CancellationTokenSource? _workCts;
    private CancellationTokenSource? _attemptCts;

    public PairingStage Stage { get; private set; } = PairingStage.Find();
    public string? FoundCode { get; private set; }

    public event Action<PairingStage>? StageChanged;

    public PairingFlow(
        IHostVault vault,
        RemoteScope scope = RemoteScope.Inference,
        string deviceKind = "windows",
        IPairingTransport? transport = null)
    {
        _vault = vault;
        _scope = scope;
        _deviceKind = deviceKind;
        _transport = transport ?? new NetworkPairingTransport();
    }

    public void Dispose() => Cancel();

    public Task RequestAsync(NearbyHost host)
    {
        var target = new PairingTarget(host.Id, host.Addresses, host.Port);
        return BeginAsync(PairingStage.Wait(host.Name), ct => AskAsync(target, host.Id, ct));
    }

    public Task RequestAsync(string address, int port)
    {
        var trimmed = address.Trim();
        var target = new PairingTarget(Addresses: [trimmed], Port: port);
        return BeginAsync(PairingStage.Wait(trimmed), ct => AskAsync(target, null, ct));
    }

    public void Cancel()
    {
        _workCts?.Cancel();
        _attemptCts?.Cancel();
        _workCts?.Dispose();
        _attemptCts?.Dispose();
        _workCts = null;
        _attemptCts = null;

        if (_session is { Secret: not null, IsOver: false } active)
            WithdrawInBackground(active);

        _session = null;
        FoundCode = null;
        SetStage(PairingStage.Find());
    }

    /// <summary>Submits the verification code (<c>XXXX-XXXX</c>) and 6-digit PIN.</summary>
    public Task SubmitAsync(string verificationCode, string pin)
    {
        if (Stage.Kind != PairingStageKind.Codes || _session is not { } session)
            return Task.CompletedTask;

        var name = Stage.HostName ?? session.Identity.Name;
        var until = Stage.Until;
        var expectedCode = HostProof.FormatShortCode(session.Identity.Id, session.Identity.Fingerprint);

        if (HostProof.NormalizeShortCode(verificationCode) != expectedCode)
        {
            SetStage(PairingStage.Codes(name, until, PairingProblem.WrongVerificationCode()));
            return Task.CompletedTask;
        }

        var normalizedPin = HostProof.NormalizePin(pin);
        if (normalizedPin is null)
        {
            SetStage(PairingStage.Codes(name, until, PairingProblem.WrongPin()));
            return Task.CompletedTask;
        }

        SetStage(PairingStage.Checking(name));
        _attemptCts?.Cancel();
        _attemptCts?.Dispose();
        _attemptCts = new CancellationTokenSource();
        var ct = _attemptCts.Token;

        return RunSubmitAsync(session, name, until, normalizedPin, ct);
    }

    private async Task RunSubmitAsync(Session session, string name, DateTimeOffset? until, string pin, CancellationToken ct)
    {
        try
        {
            var host = await CompletePairAsync(session, pin, code: null, ct);
            if (!ct.IsCancellationRequested) Finish(host);
        }
        catch (OperationCanceledException) { }
        catch (Exception ex)
        {
            if (ct.IsCancellationRequested) return;
            var problem = MapError(ex);
            var canTryAgain = problem.Kind is PairingProblemKind.WrongPin or PairingProblemKind.Unreachable;
            if (canTryAgain && _session?.IsOver == false)
                SetStage(PairingStage.Codes(name, until, problem));
            else
                Fail(canTryAgain ? PairingProblem.Expired() : problem);
        }
    }

    /// <summary>Pairs using a full pairing code (<c>portato-pair-v1:&lt;base64url JSON&gt;</c>).</summary>
    public Task PairWithCodeAsync(string rawCode)
    {
        var code = PairingCode.TryParse(rawCode);
        if (code is null)
        {
            Refuse(PairingProblem.BadPairingCode());
            return Task.CompletedTask;
        }
        if (code.ExpiresAt <= DateTimeOffset.UtcNow)
        {
            Refuse(PairingProblem.PairingCodeExpired());
            return Task.CompletedTask;
        }
        if (code.Scope != RemoteScope.Control && _scope != RemoteScope.Inference)
        {
            Refuse(PairingProblem.EngineOnly());
            return Task.CompletedTask;
        }

        return BeginAsync(PairingStage.Checking(code.HostName), async ct =>
        {
            var target = new PairingTarget(code.HostId, code.Addresses, code.Port, code.Relay);
            var session = await IdentifyAsync(target, code.HostId, code.Fingerprint, ct);
            var expectedCode = HostProof.FormatShortCode(session.Identity.Id, session.Identity.Fingerprint);
            if (code.ShortCode != expectedCode)
                throw PairingProblem.IdentityMismatch().ToException();

            try
            {
                var host = await CompletePairAsync(session, code.Pin, code, ct);
                if (!ct.IsCancellationRequested) Finish(host);
            }
            catch (PairingProblemException ex) when (ex.Problem.Kind is PairingProblemKind.WrongPin or PairingProblemKind.Expired)
            {
                throw PairingProblem.PairingCodeExpired().ToException();
            }
        });
    }

    /// <summary>Sends <c>DELETE /remote/pair</c> to cleanly unpair from the host, then removes it locally.</summary>
    public async Task ForgetRemoteAsync(PairedHost host, CancellationToken cancellationToken = default)
    {
        var secrets = _vault.ReadSecrets(host.Id);
        if (secrets is not null)
        {
            try
            {
                var target = new PairingTarget(host.Id, host.Addresses, host.Port, secrets.Relay);
                var headers = new List<(string, string)>
                {
                    ("Authorization", $"Bearer {secrets.Token}"),
                    ("x-portato-device-name", Uri.EscapeDataString(_vault.DeviceName)),
                    ("x-portato-device-host-id", _vault.DeviceId)
                };
                await _transport.SendAsync(target, "DELETE", PairPath, headers, null, host.Fingerprint, AnswerLimit, cancellationToken);
            }
            catch
            {
                // Best-effort remote notification; always forget locally.
            }
        }
        _vault.Forget(host.Id);
    }

    /// <summary>Checks host liveness via authenticated <c>GET /remote/ping</c>.</summary>
    public async Task<EngineOffReason?> PingAsync(PairedHost host, CancellationToken cancellationToken = default)
    {
        var engine = _vault.CreateEngine(host);
        return await engine.PingAsync(cancellationToken);
    }

    private async Task BeginAsync(PairingStage initial, Func<CancellationToken, Task> work)
    {
        Cancel();
        SetStage(initial);
        _workCts = new CancellationTokenSource();
        var ct = _workCts.Token;
        try
        {
            await work(ct);
        }
        catch (OperationCanceledException) { }
        catch (Exception ex)
        {
            if (!ct.IsCancellationRequested) Fail(MapError(ex));
        }
    }

    private async Task AskAsync(PairingTarget target, string? expectedId, CancellationToken ct)
    {
        var session = await IdentifyAsync(target, expectedId, pinnedFingerprint: null, ct);
        ct.ThrowIfCancellationRequested();

        var identity = session.Identity;
        if (identity.Scopes.Count == 0)
            throw PairingProblem.SharingOff().ToException();

        if (expectedId is not null)
            FoundCode = HostProof.FormatShortCode(identity.Id, identity.Fingerprint);

        if (identity.IsPairingOpen && identity.Scopes.Contains(_scope))
        {
            _session = session;
            SetStage(PairingStage.Codes(identity.Name));
            return;
        }

        session.Secret = HostProof.RandomHex(16);
        _session = session;

        var reqBody = new JsonObject
        {
            ["requestSecret"] = session.Secret,
            ["deviceName"] = _vault.DeviceName,
            ["deviceHostId"] = _vault.DeviceId,
            ["deviceKind"] = _deviceKind,
            ["scope"] = _scope.ToRawValue()
        };

        var answer = await SendPinnedAsync("POST", RequestPath, session, reqBody, AnswerLimit, ct);
        ct.ThrowIfCancellationRequested();

        switch (answer.Status)
        {
            case 202:
                var expiresMs = answer.Json is JsonObject reqObj
                    ? RemoteHostIdentity.TryGetDouble(reqObj, "expiresAt")
                    : null;
                var until = expiresMs is > 0
                    ? DateTimeOffset.FromUnixTimeMilliseconds((long)expiresMs.Value)
                    : DateTimeOffset.UtcNow.AddSeconds(60);
                SetStage(PairingStage.Ask(identity.Name, until));
                await FollowRequestAsync(session, ct);
                break;
            case 404 or 405:
                session.Secret = null;
                SetStage(PairingStage.Codes(identity.Name));
                break;
            case 403:
                throw MapForbidden(answer.Json).ToException();
            case 409:
                throw PairingProblem.Expired().ToException();
            case 429:
                var words = TryGetNestedString(answer.Json, "error", "message") ?? "";
                throw (words.Contains("declined", StringComparison.Ordinal) || words.Contains("too often", StringComparison.Ordinal)
                    ? PairingProblem.CoolDown()
                    : PairingProblem.Busy()).ToException();
            default:
                throw PairingProblem.Refused("The host did not accept the request.").ToException();
        }
    }

    private async Task<Session> IdentifyAsync(
        PairingTarget target,
        string? expectedId,
        string? pinnedFingerprint,
        CancellationToken ct)
    {
        var answer = await _transport.SendAsync(
            target, "GET", RemoteHostIdentity.InfoPath, null, null, pinnedFingerprint, AnswerLimit, ct);

        if (!answer.IsOk) throw PairingProblem.IdentityMismatch().ToException();
        var identity = RemoteHostIdentity.TryParse(answer.Json, answer.LeafFingerprint);
        if (identity is null || (expectedId is not null && expectedId != identity.Id))
            throw PairingProblem.IdentityMismatch().ToException();

        var resolvedTarget = target;
        if (answer.ConnectedAddress is not null && answer.ConnectedPort is > 0)
        {
            resolvedTarget = new PairingTarget(
                ServiceHostId: null,
                Addresses: [answer.ConnectedAddress],
                Port: answer.ConnectedPort.Value,
                Relay: target.Relay);
        }

        return new Session
        {
            Identity = identity,
            Target = resolvedTarget,
            ConnectedAddress = answer.ConnectedAddress,
            ConnectedPort = answer.ConnectedPort
        };
    }

    private async Task FollowRequestAsync(Session session, CancellationToken ct)
    {
        var known = "pending";
        var failures = 0;

        while (!ct.IsCancellationRequested)
        {
            PinnedHttpResponse answer;
            try
            {
                answer = await SendPinnedAsync(
                    "GET",
                    $"{RequestPath}?wait={PollSeconds}&status={known}",
                    session,
                    body: null,
                    limit: TimeSpan.FromSeconds(PollSeconds + 10),
                    ct);
            }
            catch (OperationCanceledException) { throw; }
            catch
            {
                if (++failures >= MaxPollFailures) throw PairingProblem.Unreachable().ToException();
                await Task.Delay(TimeSpan.FromSeconds(1), ct);
                continue;
            }

            ct.ThrowIfCancellationRequested();
            if (!answer.IsOk && answer.Status != 404)
            {
                if (++failures >= MaxPollFailures) throw PairingProblem.Unreachable().ToException();
                await Task.Delay(TimeSpan.FromSeconds(1), ct);
                continue;
            }

            failures = 0;
            var pollObj = answer.IsOk ? answer.Json as JsonObject : null;
            var status = answer.IsOk
                ? (pollObj is not null ? RemoteHostIdentity.TryGetString(pollObj, "status") : null)
                : "expired";
            switch (status)
            {
                case "pending":
                    break;
                case "approved":
                    known = "approved";
                    if (Stage.Kind == PairingStageKind.Ask)
                    {
                        var pinExpMs = pollObj is not null
                            ? RemoteHostIdentity.TryGetDouble(pollObj, "pinExpiresAt")
                            : null;
                        DateTimeOffset? pinUntil = pinExpMs is > 0
                            ? DateTimeOffset.FromUnixTimeMilliseconds((long)pinExpMs.Value)
                            : null;
                        SetStage(PairingStage.Codes(Stage.HostName ?? session.Identity.Name, pinUntil));
                    }
                    break;
                case "denied":
                    throw PairingProblem.Denied().ToException();
                case "paired":
                    return;
                default:
                    session.IsOver = true;
                    if (Stage.Kind == PairingStageKind.Checking) return;
                    throw PairingProblem.Expired().ToException();
            }
        }
    }

    private async Task<PairedHost> CompletePairAsync(
        Session session,
        string pin,
        PairingCode? code,
        CancellationToken ct)
    {
        var identity = session.Identity;
        var body = new JsonObject
        {
            ["pinProof"] = HostProof.ComputePinProof(pin, identity.Id, identity.Fingerprint),
            ["deviceName"] = _vault.DeviceName,
            ["deviceHostId"] = _vault.DeviceId,
            ["deviceKind"] = _deviceKind,
            ["scope"] = _scope.ToRawValue()
        };
        if (session.Secret is not null) body["requestSecret"] = session.Secret;

        var answer = await _transport.SendAsync(
            session.Target, "POST", PairPath, null, body, identity.Fingerprint, AnswerLimit, ct);
        var reply = answer.Json;
        if (!answer.IsOk) throw MapPairRefusal(answer.Status, reply).ToException();

        var proof = RemoteHostIdentity.TryVerifyProof(reply, answer.LeafFingerprint);
        if (proof is null || proof.Value.Id != identity.Id || proof.Value.Fingerprint != identity.Fingerprint)
            throw PairingProblem.IdentityMismatch().ToException();

        var replyObj = reply as JsonObject;
        var token = replyObj is not null ? RemoteHostIdentity.TryGetString(replyObj, "deviceToken") : null;
        var scopeRaw = replyObj is not null ? RemoteHostIdentity.TryGetString(replyObj, "scope") : null;
        if (string.IsNullOrEmpty(token) || scopeRaw != _scope.ToRawValue())
            throw PairingProblem.Refused("The host gave an answer that this app cannot read.").ToException();

        var relay = code?.Relay;
        if (replyObj is not null && replyObj.ContainsKey("relay"))
        {
            relay = replyObj["relay"] is null ? null : RelayAddress.TryParseRoute(replyObj["relay"]) ?? relay;
        }

        var addresses = new List<string>();
        var primary = answer.ConnectedAddress ?? session.ConnectedAddress;
        if (!string.IsNullOrEmpty(primary)) addresses.Add(primary);
        if (code is not null)
        {
            foreach (var a in code.Addresses)
            {
                if (!addresses.Contains(a, StringComparer.Ordinal)) addresses.Add(a);
            }
        }

        var port = answer.ConnectedPort ?? session.ConnectedPort ?? code?.Port ?? 443;
        var host = new PairedHost(
            Id: proof.Value.Id,
            Name: proof.Value.Name,
            Addresses: addresses,
            Port: port,
            Fingerprint: proof.Value.Fingerprint,
            IdentityPublicKeyPem: proof.Value.Pem,
            DeviceKind: replyObj is not null ? RemoteHostIdentity.TryGetString(replyObj, "deviceKind") : null,
            HasRelay: relay is not null,
            PairedAt: DateTimeOffset.UtcNow);

        if (!_vault.Save(host, new HostSecrets(token, relay)))
            throw PairingProblem.Refused("This device could not store the pairing.").ToException();

        return host;
    }

    private Task<PinnedHttpResponse> SendPinnedAsync(
        string method,
        string path,
        Session session,
        JsonNode? body,
        TimeSpan limit,
        CancellationToken ct)
    {
        List<(string, string)>? headers = null;
        if (method == "GET" && session.Secret is not null)
            headers = [(PairRequestSecretHeader, session.Secret)];
        return _transport.SendAsync(session.Target, method, path, headers, body, session.Identity.Fingerprint, limit, ct);
    }

    private void WithdrawInBackground(Session session)
    {
        var secret = session.Secret;
        if (secret is null) return;
        _ = Task.Run(async () =>
        {
            try
            {
                await _transport.SendAsync(
                    session.Target,
                    "DELETE",
                    RequestPath,
                    [(PairRequestSecretHeader, secret)],
                    null,
                    session.Identity.Fingerprint,
                    AnswerLimit,
                    CancellationToken.None);
            }
            catch { }
        });
    }

    private void Refuse(PairingProblem problem)
    {
        Cancel();
        SetStage(PairingStage.Failed(problem));
    }

    private void Fail(PairingProblem problem)
    {
        _workCts?.Cancel();
        _attemptCts?.Cancel();
        if (problem.Kind == PairingProblemKind.EngineOnly && _session is { IsOver: false } active)
            WithdrawInBackground(active);
        _session = null;
        SetStage(PairingStage.Failed(problem));
    }

    private void Finish(PairedHost host)
    {
        _workCts?.Cancel();
        _session = null;
        SetStage(PairingStage.Paired(host));
    }

    private void SetStage(PairingStage stage)
    {
        Stage = stage;
        StageChanged?.Invoke(stage);
    }

    private PairingProblem MapForbidden(JsonNode? answer)
    {
        if (TryGetNestedString(answer, "error", "type") == "sharing_disabled")
            return PairingProblem.SharingOff();
        return _scope == RemoteScope.Control
            ? PairingProblem.EngineOnly()
            : PairingProblem.Refused("The host did not accept the pairing.");
    }

    private PairingProblem MapPairRefusal(int status, JsonNode? answer)
    {
        var words = TryGetNestedString(answer, "error", "message") ?? "";
        return status switch
        {
            401 when words.Contains("Invalid pairing PIN", StringComparison.Ordinal) => PairingProblem.WrongPin(),
            401 when words.Contains("another device", StringComparison.Ordinal) =>
                PairingProblem.Refused("The host shows this PIN for another device."),
            401 => PairingProblem.Expired(),
            403 => MapForbidden(answer),
            429 when words.Contains("locked", StringComparison.Ordinal) =>
                PairingProblem.Refused("The host closed pairing after 5 wrong PINs. Send a new request."),
            429 => PairingProblem.Busy(),
            _ => PairingProblem.Refused("The host did not accept the pairing.")
        };
    }

    private static string? TryGetNestedString(JsonNode? node, string outerKey, string innerKey) =>
        node is JsonObject outer
        && outer.TryGetPropertyValue(outerKey, out var innerNode)
        && innerNode is JsonObject inner
            ? RemoteHostIdentity.TryGetString(inner, innerKey)
            : null;

    private static PairingProblem MapError(Exception ex) => ex switch
    {
        PairingProblemException ppe => ppe.Problem,
        HostEngineException { LinkProblem: LinkProblem.IdentityChanged } => PairingProblem.IdentityMismatch(),
        _ => PairingProblem.Unreachable()
    };
}
