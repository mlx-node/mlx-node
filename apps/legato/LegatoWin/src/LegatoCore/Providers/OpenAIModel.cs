using System.Globalization;
using System.Text.Json.Nodes;
using LegatoCore.Model;
using LegatoCore.Prompts;

namespace LegatoCore.Providers;

/// <summary>The Responses API of OpenAI.</summary>
public sealed class OpenAIModel : ITextModel
{
    public const string Address = "https://api.openai.com";

    public Provider Provider => Provider.OpenAI;
    public AnswerFormat Format => AnswerFormat.Schema;
    public int Width => 2;

    private static readonly Dictionary<string, string> Families = new(StringComparer.Ordinal)
    {
        ["luna"] = "Fast",
        ["mini"] = "Fast",
        ["nano"] = "Fast",
        ["terra"] = "Balanced",
        ["sol"] = "Best, slower",
        ["astra"] = "Best, slower"
    };

    private readonly string _key;
    private readonly ModelChoice _choice;
    private readonly IModelTransport _transport;
    private readonly ThinkingMemory _memory;

    public OpenAIModel(string key, ModelChoice choice, IModelTransport transport, ThinkingMemory? memory = null)
    {
        _key = key;
        _choice = choice;
        _transport = transport;
        _memory = memory ?? new ThinkingMemory();
    }

    public string NameFor(PromptTask task) => Provider.ModelFor(task, _choice);

    private Dictionary<string, string> Headers => new(StringComparer.OrdinalIgnoreCase)
    {
        ["Authorization"] = $"Bearer {_key}"
    };

    public static ThinkingConfig Thinking(string model)
    {
        var takesNone = model is "gpt-6-luna" or "gpt-6.1-terra"
            || model.StartsWith("gpt-6-luna-", StringComparison.Ordinal)
            || model.StartsWith("gpt-6.1-terra-", StringComparison.Ordinal);
        return ThinkingConfig.Level(takesNone ? "none" : "low");
    }

    public IAsyncEnumerable<string> AnswerAsync(PromptSpec prompt, CancellationToken cancellationToken = default)
    {
        var model = NameFor(prompt.Task);
        var headers = Headers;
        return Asking.StreamAsync(
            model: model,
            thinking: Thinking(model),
            memory: _memory,
            transport: _transport,
            events: new ResponseEvents(model),
            buildRequest: thinking =>
            {
                var body = new JsonObject
                {
                    ["model"] = model,
                    ["instructions"] = prompt.System,
                    ["input"] = prompt.User,
                    ["store"] = false,
                    ["stream"] = true
                };
                if (thinking.Mode == ThinkingMode.Level && thinking.LevelName is not null)
                    body["reasoning"] = new JsonObject { ["effort"] = thinking.LevelName };
                if (prompt.Schema is not null)
                {
                    body["text"] = new JsonObject
                    {
                        ["format"] = new JsonObject
                        {
                            ["type"] = "json_schema",
                            ["name"] = "check",
                            ["strict"] = true,
                            ["schema"] = prompt.Schema.DeepClone()
                        }
                    };
                }
                return new ModelRequest(
                    Path: "/v1/responses",
                    Headers: new Dictionary<string, string>(headers, StringComparer.OrdinalIgnoreCase),
                    Body: body,
                    Limit: prompt.LimitForThinking(thinking != ThinkingConfig.Level("none")));
            },
            mapProblem: (status, respHeaders, body) =>
                ResponseEvents.MapProblem(model, status, respHeaders, body?["error"]),
            cancellationToken: cancellationToken);
    }

    public async Task<IReadOnlyList<ModelInfo>> ModelsAsync(CancellationToken cancellationToken = default)
    {
        var reply = await _transport.SendAsync(
            new ModelRequest(Path: "/v1/models", Method: "GET", Headers: Headers, Limit: TimeSpan.FromSeconds(15)),
            cancellationToken);
        var body = await reply.ReadJsonAsync(cancellationToken);
        if (reply.Status != 200)
        {
            if (body?["error"]?["message"]?.GetValue<string>()?.Contains("api.model.read", StringComparison.Ordinal) == true)
            {
                var own = new[] { Provider.DefaultModel(PromptTask.Check), Provider.DefaultModel(PromptTask.Rewrite) }
                    .Where(id => id is not null)
                    .Select(id => Info(id!))
                    .Where(info => info is not null)
                    .Select(info => info!);
                return ModelList.Sorted(own, Provider);
            }
            throw ResponseEvents.MapProblem("", reply.Status, reply.Headers, body?["error"]).ToException();
        }

        var models = new List<ModelInfo>();
        if (body?["data"] is JsonArray arr)
        {
            foreach (var row in arr)
            {
                if (row?["id"]?.GetValue<string>() is { } id && Info(id) is { } info)
                    models.Add(info);
            }
        }
        models.Sort((a, b) => CompareNumericDescending(a.Id, b.Id));
        return ModelList.Sorted(models, Provider);
    }

    public static ModelInfo? Info(string id)
    {
        var words = id.Split('-', StringSplitOptions.RemoveEmptyEntries);
        if (words.Length < 2 || words[0] != "gpt") return null;

        var ver = words[1];
        if (!ver.All(c => char.IsAsciiDigit(c) || c == '.')) return null;
        var dot = ver.IndexOf('.');
        var majorStr = dot >= 0 ? ver[..dot] : ver;
        if (!int.TryParse(majorStr, out var major) || major < 5) return null;

        for (var i = 2; i < words.Length; i++)
        {
            if (!Families.ContainsKey(words[i])) return null;
        }

        var nameParts = new List<string> { $"GPT-{ver}" };
        for (var i = 2; i < words.Length; i++)
            nameParts.Add(CultureInfo.InvariantCulture.TextInfo.ToTitleCase(words[i]));
        var detail = words.Length > 2 && Families.TryGetValue(words[2], out var d) ? d : "";
        return new ModelInfo(id, string.Join(' ', nameParts), Detail: detail);
    }

    private static int CompareNumericDescending(string a, string b)
    {
        int ia = 0, ib = 0;
        while (ia < a.Length && ib < b.Length)
        {
            if (char.IsAsciiDigit(a[ia]) && char.IsAsciiDigit(b[ib]))
            {
                int sa = ia, sb = ib;
                while (ia < a.Length && char.IsAsciiDigit(a[ia])) ia++;
                while (ib < b.Length && char.IsAsciiDigit(b[ib])) ib++;
                var na = long.Parse(a[sa..ia], CultureInfo.InvariantCulture);
                var nb = long.Parse(b[sb..ib], CultureInfo.InvariantCulture);
                var cmp = nb.CompareTo(na);
                if (cmp != 0) return cmp;
            }
            else
            {
                var cmp = string.Compare(a[ia].ToString(), b[ib].ToString(), StringComparison.Ordinal);
                if (cmp != 0) return -cmp;
                ia++;
                ib++;
            }
        }
        return b.Length.CompareTo(a.Length);
    }
}

public sealed class ResponseEvents : IAnswerEvents
{
    private readonly string _model;
    public bool IsWhole { get; private set; }

    public ResponseEvents(string model) => _model = model;

    public string? Read(ServerEvent ev)
    {
        JsonNode? json;
        try { json = JsonNode.Parse(ev.Data); }
        catch { return null; }

        switch (json?["type"]?.GetValue<string>())
        {
            case "response.output_text.delta":
                return json["delta"]?.GetValue<string>();
            case "response.refusal.delta":
                throw WritingProblem.Declined().ToException();
            case "response.completed":
                IsWhole = true;
                return null;
            case "response.incomplete":
                var reason = json["response"]?["incomplete_details"]?["reason"]?.GetValue<string>();
                throw (reason == "content_filter" ? WritingProblem.Declined() : WritingProblem.TextTooLong()).ToException();
            case "response.failed":
                throw MapProblem(_model, 200, new Dictionary<string, string>(), json["response"]?["error"]).ToException();
            case "error":
                throw MapProblem(_model, 200, new Dictionary<string, string>(), json["error"] ?? json).ToException();
            default:
                return null;
        }
    }

    public static WritingProblem MapProblem(
        string model,
        int status,
        IReadOnlyDictionary<string, string> headers,
        JsonNode? error)
    {
        const Provider provider = Provider.OpenAI;
        var code = error?["code"]?.GetValue<string>() ?? error?["type"]?.GetValue<string>() ?? "";
        if (code is "credit_balance_exhausted" or "insufficient_quota")
            return WritingProblem.NoCredit(provider);
        if (code.EndsWith("_limit_exceeded", StringComparison.Ordinal) && code != "rate_limit_exceeded")
            return WritingProblem.NoCredit(provider);

        var msg = error?["message"]?.GetValue<string>()?.ToLowerInvariant() ?? "";
        var isBlocked = code == "invalid_prompt" && msg.Contains("policy", StringComparison.Ordinal);
        if (isBlocked
            || code.EndsWith("_policy", StringComparison.Ordinal)
            || code.EndsWith("_policy_violation", StringComparison.Ordinal))
        {
            return WritingProblem.Declined();
        }

        if (code == "context_length_exceeded" || status == 413) return WritingProblem.TextTooLong();
        if (code == "model_not_found" || status == 404) return WritingProblem.ModelNotFound(provider, model);
        if (code == "missing_scope") return WritingProblem.Other("The key has no access to this model.");
        if (status == 401 || code == "invalid_api_key") return WritingProblem.WrongKey(provider);
        if (status == 403)
            return code.Contains("region", StringComparison.Ordinal)
                ? WritingProblem.RegionNotSupported(provider)
                : WritingProblem.Other("The key has no access to this model.");
        if (status == 429 || code == "rate_limit_exceeded")
            return WritingProblem.RateLimited(provider, WebProblem.RetryAfter(headers));
        if (status >= 500 || code is "server_error" or "server_is_overloaded")
            return WritingProblem.Overloaded(provider);
        return WritingProblem.Other($"The model did not take the request ({status}).");
    }
}
