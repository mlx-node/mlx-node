using System.Runtime.CompilerServices;
using System.Text.Json.Nodes;
using LegatoCore.Model;
using LegatoCore.Prompts;
using LegatoCore.Remote;

namespace LegatoCore.Providers;

/// <summary>The engine of the person's own computer (local or paired via PQ-TLS / Relay).</summary>
public sealed class PortatoModel : ITextModel
{
    public const string OwnModel = "legato";

    public Provider Provider => Provider.Portato;
    public AnswerFormat Format => AnswerFormat.Lines;
    public int Width => 1;

    private readonly string _hostId;
    private readonly string _hostName;
    private readonly string? _placeName;
    private readonly ModelChoice _choice;
    private readonly IModelTransport _transport;
    private readonly PortatoEngine _engine;
    private readonly ThinkingMemory _memory;

    public PortatoModel(
        string hostId,
        string hostName,
        ModelChoice choice,
        IModelTransport transport,
        PortatoEngine engine,
        string? placeName = null,
        ThinkingMemory? memory = null)
    {
        _hostId = hostId;
        _hostName = hostName;
        _placeName = placeName;
        _choice = choice;
        _transport = transport;
        _engine = engine;
        _memory = memory ?? new ThinkingMemory();
    }

    public string NameFor(PromptTask task) => $"{_hostId}/{Picked(task) ?? OwnModel}";

    private string? Picked(PromptTask task) => task == PromptTask.Check ? _choice.Check : _choice.Rewrite;

    public async IAsyncEnumerable<string> AnswerAsync(
        PromptSpec prompt,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var picked = Picked(prompt.Task);
        IAsyncEnumerator<string>? enumerator = null;
        try
        {
            PortatoEngine.Facts facts;
            try
            {
                facts = await _engine.GetFactsAsync(_transport, picked, cancellationToken);
            }
            catch (Exception ex)
            {
                throw await TranslateErrorAsync(ex, picked, cancellationToken);
            }

            var model = picked ?? facts.Start ?? OwnModel;
            var thinking = facts.Thinking(picked ?? facts.Answering, prompt.Task);
            enumerator = AskAsync(prompt, model, thinking, cancellationToken).GetAsyncEnumerator(cancellationToken);

            while (true)
            {
                bool moved;
                try
                {
                    moved = await enumerator.MoveNextAsync();
                }
                catch (Exception ex)
                {
                    throw await TranslateErrorAsync(ex, picked, cancellationToken);
                }
                if (!moved) break;
                yield return enumerator.Current;
            }

            cancellationToken.ThrowIfCancellationRequested();
            if (prompt.Task == PromptTask.Rewrite && picked is null)
            {
                _ = Task.Run(() => _engine.LookAsync(_transport), CancellationToken.None);
            }
        }
        finally
        {
            if (enumerator is not null)
                await enumerator.DisposeAsync();
        }
    }

    private IAsyncEnumerable<string> AskAsync(
        PromptSpec prompt,
        string model,
        ThinkingConfig thinking,
        CancellationToken cancellationToken)
    {
        return Asking.StreamAsync(
            model: model,
            thinking: thinking,
            memory: _memory,
            transport: _transport,
            events: new MessageEvents(Provider, model),
            buildRequest: t =>
            {
                var room = t.Mode == ThinkingMode.Off ? 0 : 4000;
                var body = new JsonObject
                {
                    ["model"] = model,
                    ["max_tokens"] = prompt.OutputTokens + room,
                    ["system"] = prompt.System,
                    ["stream"] = true,
                    ["messages"] = new JsonArray(new JsonObject
                    {
                        ["role"] = "user",
                        ["content"] = prompt.User
                    })
                };
                if (prompt.Temperature is { } temp) body["temperature"] = temp;
                if (t.Mode == ThinkingMode.Off)
                {
                    body["thinking"] = new JsonObject { ["type"] = "disabled" };
                    body["extra_body"] = new JsonObject { ["reasoning_effort"] = "none" };
                }
                else if (t.Mode == ThinkingMode.Level && t.LevelName is not null)
                {
                    var extra = new JsonObject { ["reasoning_effort"] = t.LevelName };
                    if (prompt.Task == PromptTask.Rewrite) extra["thinking_budget"] = 1024;
                    body["extra_body"] = extra;
                }
                return new ModelRequest(Path: "/v1/messages", Body: body, Limit: prompt.Limit);
            },
            mapProblem: (status, headers, body) =>
                MessageEvents.MapProblem(Provider, model, status, headers, body?["error"]),
            cancellationToken: cancellationToken);
    }

    private async Task<Exception> TranslateErrorAsync(Exception error, string? picked, CancellationToken cancellationToken)
    {
        if (cancellationToken.IsCancellationRequested || error is OperationCanceledException)
            return new OperationCanceledException(cancellationToken);

        if (error is WritingProblemException wpe)
        {
            switch (wpe.Problem.Kind)
            {
                case WritingProblemKind.Offline:
                    return WritingProblem.HostAway(_hostName).ToException();
                case WritingProblemKind.ModelNotFound:
                    return picked is null ? WritingProblem.NoModel(_hostName).ToException() : error;
                case WritingProblemKind.Timeout:
                    var isLoading = await _engine.IsLoadingAsync(_transport, CancellationToken.None);
                    return isLoading ? WritingProblem.EngineStarting(_placeName ?? _hostName).ToException() : error;
            }
        }
        return error;
    }

    public async Task<IReadOnlyList<ModelInfo>> ModelsAsync(CancellationToken cancellationToken = default)
    {
        try
        {
            var facts = await _engine.GetFactsAsync(_transport, isFresh: true, cancellationToken);
            if (facts.Rows.Count == 0) throw WritingProblem.NoModel(_hostName).ToException();

            var answering = facts.Answering;
            var models = facts.Rows.Select(row =>
            {
                var isOwn = row.Id == answering;
                return new ModelInfo(
                    Id: row.Id,
                    Name: row.Name,
                    Build: row.Build,
                    Detail: row.Id == facts.Loaded ? "Loaded now" : "",
                    IsDefaultForChecks: isOwn,
                    IsDefaultForRewrites: isOwn);
            }).ToList();

            return [.. models.Where(m => m.IsDefaultForChecks), .. models.Where(m => !m.IsDefaultForChecks)];
        }
        catch (Exception ex)
        {
            throw await TranslateErrorAsync(ex, picked: null, cancellationToken);
        }
    }
}

/// <summary>What the engine of a computer said about its models, cached for a minute.</summary>
public sealed class PortatoEngine
{
    public sealed record Row(string Id, string Base, string Variant, IReadOnlyList<string> Efforts)
    {
        public string Name => ModelTitle.Words(Base);
        public string? Build => string.IsNullOrEmpty(Variant) ? null : Variant;
    }

    public sealed record Facts(
        IReadOnlyList<Row> Rows,
        string? Loaded = null,
        string? Start = null,
        string? Answering = null)
    {
        public ThinkingConfig Thinking(string? model, PromptTask task)
        {
            var row = Rows.FirstOrDefault(r => r.Id == model);
            if (row is null) return ThinkingConfig.Off;
            var little = task == PromptTask.Rewrite
                ? row.Efforts.FirstOrDefault(e => e is "minimal" or "low")
                : null;
            var level = little ?? row.Efforts.FirstOrDefault();
            return level is null or "none" ? ThinkingConfig.Off : ThinkingConfig.Level(level);
        }
    }

    private static readonly TimeSpan Life = TimeSpan.FromSeconds(60);
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(8);

    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly Func<DateTimeOffset> _now;
    private readonly Func<string?>? _startModel;
    private readonly Action<Facts> _learned;
    private (Facts Facts, DateTimeOffset At)? _known;

    public PortatoEngine(
        Func<DateTimeOffset>? now = null,
        Func<string?>? startModel = null,
        Action<Facts>? learned = null)
    {
        _now = now ?? (() => DateTimeOffset.UtcNow);
        _startModel = startModel;
        _learned = learned ?? (_ => { });
    }

    public async Task LookAsync(IModelTransport transport, CancellationToken cancellationToken = default)
    {
        await _gate.WaitAsync(cancellationToken);
        try
        {
            if (_known is { } known)
            {
                try
                {
                    var health = await GetAsync("/v1/health", transport, cancellationToken);
                    var loaded = FindLoaded(health, known.Facts);
                    if (loaded == known.Facts.Loaded) return;
                }
                catch
                {
                    // Fall through to full refresh
                }
            }
            try { await GetFactsLockedAsync(transport, isFresh: true, cancellationToken); } catch { }
        }
        finally
        {
            _gate.Release();
        }
    }

    public async Task<Facts> GetFactsAsync(
        IModelTransport transport,
        string? picked,
        CancellationToken cancellationToken = default)
    {
        await _gate.WaitAsync(cancellationToken);
        try
        {
            var wasKnown = _known is not null;
            var facts = await GetFactsLockedAsync(transport, isFresh: false, cancellationToken);
            if (picked is null) return facts;
            bool IsThere(Facts f) => f.Rows.Any(r => r.Id == picked);
            if (!IsThere(facts) && wasKnown)
                facts = await GetFactsLockedAsync(transport, isFresh: true, cancellationToken);
            if (!IsThere(facts))
                throw WritingProblem.ModelNotFound(Provider.Portato, picked).ToException();
            return facts;
        }
        finally
        {
            _gate.Release();
        }
    }

    public async Task<Facts> GetFactsAsync(
        IModelTransport transport,
        bool isFresh = false,
        CancellationToken cancellationToken = default)
    {
        await _gate.WaitAsync(cancellationToken);
        try
        {
            return await GetFactsLockedAsync(transport, isFresh, cancellationToken);
        }
        finally
        {
            _gate.Release();
        }
    }

    private async Task<Facts> GetFactsLockedAsync(
        IModelTransport transport,
        bool isFresh,
        CancellationToken cancellationToken)
    {
        if (!isFresh && _known is { } known && _now() - known.At < Life)
            return known.Facts;

        var list = await GetAsync("/v1/models", transport, cancellationToken);
        var health = await GetAsync("/v1/health", transport, cancellationToken);

        var rows = new List<Row>();
        if (list?["data"] is JsonArray dataArr)
        {
            foreach (var item in dataArr)
            {
                if (item is not null && ParseRow(item) is { } row) rows.Add(row);
            }
        }

        var ids = new HashSet<string>(rows.Select(r => r.Id), StringComparer.Ordinal);
        var facts = new Facts(rows);
        var loaded = FindLoaded(health, facts);
        var lastLoadLabel = health?["lastLoad"]?["label"]?.GetValue<string>();
        var answering = loaded ?? (lastLoadLabel is not null && ids.Contains(lastLoadLabel) ? lastLoadLabel : null);
        string? start = null;

        if (loaded is null && health?["lastLoad"] is null)
        {
            start = await LastLoadedAsync(transport, ids, cancellationToken);
            answering = start;
        }
        else if (answering is null)
        {
            try { answering = await LastLoadedAsync(transport, ids, cancellationToken); } catch { }
        }

        facts = new Facts(rows, loaded, start, answering);
        _known = start is null ? (facts, _now()) : null;
        _learned(facts);
        return facts;
    }

    public async Task<bool> IsLoadingAsync(IModelTransport transport, CancellationToken cancellationToken = default)
    {
        await _gate.WaitAsync(cancellationToken);
        try
        {
            _known = null;
            var health = await GetAsync("/v1/health", transport, cancellationToken);
            return health?["status"]?.GetValue<string>() == "loading"
                || health?["work"]?["writerActive"]?.GetValue<bool>() == true;
        }
        catch
        {
            return false;
        }
        finally
        {
            _gate.Release();
        }
    }

    private async Task<string?> LastLoadedAsync(
        IModelTransport transport,
        HashSet<string> ids,
        CancellationToken cancellationToken)
    {
        if (_startModel is not null)
        {
            var s = _startModel();
            return s is not null && ids.Contains(s) ? s : null;
        }

        const long hour = 3_600_000;
        var to = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        var path = $"/remote/engine/series?from={to - 14 * 24 * hour}&to={to}&bucketMs={hour}";
        JsonNode? series;
        try
        {
            series = await GetAsync(path, transport, cancellationToken);
        }
        catch (WritingProblemException ex) when (ex.Problem.Kind is WritingProblemKind.BadAnswer or WritingProblemKind.Overloaded)
        {
            return null;
        }

        string? bestModel = null;
        var bestTs = double.NegativeInfinity;
        if (series?["loads"] is JsonArray loads)
        {
            foreach (var load in loads)
            {
                if (load?["ok"]?.GetValue<bool>() != true) continue;
                var cap = load["capability"]?.GetValue<string>() ?? "chat";
                if (cap != "chat") continue;
                var model = load["model"]?.GetValue<string>();
                if (model is null || !ids.Contains(model)) continue;
                var ts = load["ts"]?.GetValue<double>() ?? 0;
                if (ts > bestTs)
                {
                    bestTs = ts;
                    bestModel = model;
                }
            }
        }
        return bestModel;
    }

    private static async Task<JsonNode?> GetAsync(string path, IModelTransport transport, CancellationToken cancellationToken)
    {
        var reply = await transport.SendAsync(new ModelRequest(path, Method: "GET", Limit: Limit), cancellationToken);
        var body = await reply.ReadJsonAsync(cancellationToken);
        if (reply.Status != 200)
        {
            if (reply.Status == 429 || reply.Status >= 500)
                throw WritingProblem.Overloaded(Provider.Portato).ToException();
            throw WritingProblem.BadAnswer().ToException();
        }
        return body;
    }

    private static string? FindLoaded(JsonNode? health, Facts facts)
    {
        if (health?["models"]?["resident"] is not JsonArray resident) return null;
        foreach (var item in resident)
        {
            var id = item?.GetValue<string>();
            if (id is not null && facts.Rows.Any(r => r.Id == id)) return id;
        }
        return null;
    }

    private static Row? ParseRow(JsonNode json)
    {
        var id = json["id"]?.GetValue<string>();
        if (id is null || json["task"] is not null) return null;
        var modality = json["modality"]?.GetValue<string>() ?? "text";
        if (modality != "text") return null;
        var family = json["model_family"]?.GetValue<string>();
        if (family is "clairic" or "clef") return null;

        var efforts = new List<string>();
        if (json["reasoningEfforts"] is JsonArray arr)
        {
            foreach (var e in arr)
            {
                var v = e?["value"]?.GetValue<string>();
                if (v is not null) efforts.Add(v);
            }
        }
        return new Row(
            Id: id,
            Base: json["base"]?.GetValue<string>() ?? id,
            Variant: json["variant"]?.GetValue<string>() ?? "",
            Efforts: efforts);
    }
}

/// <summary>The paired computer, over its pinned PQ-TLS / Relay connection.</summary>
public sealed class HostTransport : IModelTransport
{
    private readonly RemoteHostEngine _engine;
    private readonly string _hostName;

    public HostTransport(RemoteHostEngine engine, string hostName)
    {
        _engine = engine;
        _hostName = hostName;
    }

    public async Task<ModelReply> SendAsync(ModelRequest request, CancellationToken cancellationToken = default)
    {
        try
        {
            return await _engine.StreamAsync(request.Method, request.Path, request.Body, request.Limit, cancellationToken);
        }
        catch (Exception ex)
        {
            throw Told(ex);
        }
    }

    public Exception Told(Exception error)
    {
        if (error is not HostEngineException hex) return error;
        return hex.Kind switch
        {
            HostEngineErrorKind.Timeout => WritingProblem.Timeout().ToException(),
            HostEngineErrorKind.Cut => WritingProblem.HostAway(_hostName).ToException(),
            HostEngineErrorKind.Link => hex.LinkProblem switch
            {
                LinkProblem.Unreachable or LinkProblem.HostOffline => WritingProblem.HostAway(_hostName).ToException(),
                LinkProblem.NotPaired or LinkProblem.IdentityChanged => WritingProblem.NotPaired(_hostName).ToException(),
                LinkProblem.SharingOff or LinkProblem.ControlOff => WritingProblem.SharingOff(_hostName).ToException(),
                _ => WritingProblem.HostAway(_hostName).ToException()
            },
            HostEngineErrorKind.Engine => hex.EngineOff == EngineOffReason.Starting
                ? WritingProblem.EngineStarting(_hostName).ToException()
                : WritingProblem.EngineOff(_hostName).ToException(),
            _ => error
        };
    }
}
