using System.Text.Json.Nodes;
using LegatoCore.Model;

namespace LegatoCore.Providers;

/// <summary>
/// Requests to the engine of Portato on this computer. Re-reads inference.json per request, retries once on
/// connection refused or 401 before first byte, and aborts if remote.name changes mid-request.
/// </summary>
public sealed class LocalTransport : IModelTransport
{
    private readonly LocalPortato _portato;
    private readonly Func<string, IModelTransport> _webFactory;
    private readonly object _lock = new();
    private (string Address, IModelTransport Web)? _known;

    public LocalTransport(LocalPortato portato, Func<string, IModelTransport>? webFactory = null)
    {
        _portato = portato;
        _webFactory = webFactory ?? WebTransport.ForLocalDevice;
    }

    public Task<ModelReply> SendAsync(ModelRequest request, CancellationToken cancellationToken = default) =>
        SendCheckedAsync(request, _ => true, cancellationToken);

    /// <summary>Pins a sequence of requests to the computer the person saw at the start.</summary>
    public IModelTransport Way(string? computer) => new WayTransport(this, computer);

    private sealed class WayTransport : IModelTransport
    {
        private readonly LocalTransport _all;
        private readonly string? _computer;
        public WayTransport(LocalTransport all, string? computer) => (_all, _computer) = (all, computer);

        public Task<ModelReply> SendAsync(ModelRequest request, CancellationToken cancellationToken = default) =>
            _all.SendCheckedAsync(request, ep => ep.RemoteName == _computer, cancellationToken);

        public Exception Told(Exception error) => _all.Told(error);
    }

    private async Task<ModelReply> SendCheckedAsync(
        ModelRequest request,
        Func<LocalPortato.EndpointInfo, bool> isRight,
        CancellationToken cancellationToken)
    {
        for (var attempt = 1; attempt <= 2; attempt++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var endpoint = _portato.ReadEndpoint();
            if (endpoint is null) break;
            if (!isRight(endpoint))
                throw WritingProblem.Other("Portato changed to another computer. Try again.").ToException();

            var reply = await TryAnswerAsync(request, endpoint, cancellationToken);
            if (reply is not null) return reply;
        }
        throw _portato.ClosedProblem.ToException();
    }

    private async Task<ModelReply?> TryAnswerAsync(
        ModelRequest request,
        LocalPortato.EndpointInfo endpoint,
        CancellationToken cancellationToken)
    {
        var headers = new Dictionary<string, string>(request.Headers, StringComparer.OrdinalIgnoreCase)
        {
            ["x-api-key"] = endpoint.Token
        };
        var authed = request with { Headers = headers };

        ModelReply reply;
        try
        {
            reply = await GetTransport(endpoint.Address).SendAsync(authed, cancellationToken);
        }
        catch (WritingProblemException ex) when (ex.Problem.Kind == WritingProblemKind.Offline)
        {
            return null;
        }

        if (reply.Status is not (401 or 403 or 502 or 503)) return reply;

        var body = await reply.ReadJsonAsync(cancellationToken);
        if (MapRemoteProblem(reply.Status, body?["error"], endpoint) is { } problem)
            throw problem.ToException();

        if (reply.Status == 401) return null;

        var bytes = body is not null ? System.Text.Encoding.UTF8.GetBytes(body.ToJsonString()) : [];
        reply.Body = SingleChunkAsync(bytes);
        return reply;
    }

    private static WritingProblem? MapRemoteProblem(int status, JsonNode? error, LocalPortato.EndpointInfo endpoint)
    {
        var type = error?["type"]?.GetValue<string>();
        return (status, type) switch
        {
            (401, "unauthorized") =>
                WritingProblem.Other($"{endpoint.ProblemAppName} does not know this PC any more. Pair them again in Portato."),
            (502, _) => WritingProblem.HostAway(endpoint.ProblemAppName),
            (403, "sharing_disabled") => WritingProblem.SharingOff(endpoint.ProblemPlaceName),
            (503, "engine_unavailable") =>
                error?["engine"]?.GetValue<string>() == "starting"
                    ? WritingProblem.EngineStarting(endpoint.ProblemPlaceName)
                    : WritingProblem.EngineOff(endpoint.ProblemPlaceName),
            _ => null
        };
    }

    private IModelTransport GetTransport(string address)
    {
        lock (_lock)
        {
            if (_known is { } known && known.Address == address) return known.Web;
            var created = _webFactory(address);
            _known = (address, created);
            return created;
        }
    }

    public Exception Told(Exception error)
    {
        if (error is not WritingProblemException wpe || wpe.Problem.Kind != WritingProblemKind.Offline)
            return error;
        var ep = _portato.ReadEndpoint();
        return (ep is not null ? WritingProblem.HostAway(ep.ProblemAppName) : _portato.ClosedProblem).ToException();
    }

    private static async IAsyncEnumerable<byte[]> SingleChunkAsync(byte[] bytes)
    {
        if (bytes.Length > 0) yield return bytes;
        await Task.CompletedTask;
    }
}
