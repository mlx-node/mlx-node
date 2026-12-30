using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using LegatoCore.Model;
using LegatoCore.Prompts;

namespace LegatoCore.Providers;

public enum PromptTask
{
    Check,
    Rewrite
}

/// <summary>One question to a model.</summary>
public sealed record PromptSpec(
    PromptTask Task,
    string System,
    string User,
    JsonNode? Schema = null,
    int OutputTokens = 1024,
    double? Temperature = null)
{
    /// <summary>Time to the first byte. Over the web it is also the longest silence inside the answer.</summary>
    public TimeSpan Limit => Task == PromptTask.Check ? TimeSpan.FromSeconds(20) : TimeSpan.FromSeconds(60);

    /// <summary>Limit for a company, whose model can be silent for 30 seconds while it thinks.</summary>
    public TimeSpan LimitForThinking(bool thinks) =>
        thinks && Limit < TimeSpan.FromSeconds(60) ? TimeSpan.FromSeconds(60) : Limit;
}

/// <summary>A way to one provider with its models.</summary>
public interface ITextModel
{
    Provider Provider { get; }
    AnswerFormat Format { get; }
    /// <summary>How many checks can run at once.</summary>
    int Width { get; }
    /// <summary>The model for <paramref name="task"/>, for the cache of checked sentences.</summary>
    string NameFor(PromptTask task);
    /// <summary>The answer in the pieces that come. Throws WritingProblemException or OperationCanceledException.</summary>
    IAsyncEnumerable<string> AnswerAsync(PromptSpec prompt, CancellationToken cancellationToken = default);
    Task<IReadOnlyList<ModelInfo>> ModelsAsync(CancellationToken cancellationToken = default);
}

public sealed record ModelRequest(
    string Path,
    string Method = "POST",
    Dictionary<string, string>? Headers = null,
    JsonNode? Body = null,
    TimeSpan Limit = default)
{
    public Dictionary<string, string> Headers { get; init; } = Headers ?? new(StringComparer.OrdinalIgnoreCase);
    public TimeSpan Limit { get; init; } = Limit == default ? TimeSpan.FromSeconds(30) : Limit;
}

public sealed class ModelReply
{
    public int Status { get; }
    /// <summary>Lowercase header names.</summary>
    public IReadOnlyDictionary<string, string> Headers { get; }
    public IAsyncEnumerable<byte[]> Body { get; set; }

    public ModelReply(int status, IReadOnlyDictionary<string, string> headers, IAsyncEnumerable<byte[]> body)
    {
        Status = status;
        Headers = headers;
        Body = body;
    }

    /// <summary>Reads the whole body as JSON, up to 8 MB.</summary>
    public async Task<JsonNode?> ReadJsonAsync(CancellationToken cancellationToken = default)
    {
        using var ms = new MemoryStream();
        await foreach (var piece in Body.WithCancellation(cancellationToken))
        {
            if (ms.Length < 8 * 1024 * 1024)
            {
                var toWrite = (int)Math.Min(piece.Length, 8 * 1024 * 1024 - ms.Length);
                ms.Write(piece, 0, toWrite);
            }
        }
        cancellationToken.ThrowIfCancellationRequested();
        if (ms.Length == 0) return null;
        try
        {
            return JsonNode.Parse(ms.ToArray());
        }
        catch
        {
            return null;
        }
    }
}

/// <summary>Sends a request. Throws WritingProblemException when no answer comes, or OperationCanceledException.</summary>
public interface IModelTransport
{
    Task<ModelReply> SendAsync(ModelRequest request, CancellationToken cancellationToken = default);
    /// <summary>Translates a body-stream error into a WritingProblemException if applicable.</summary>
    Exception Told(Exception error) => error;
}

/// <summary>Reads the text out of the SSE events of one provider.</summary>
public interface IAnswerEvents
{
    /// <summary>The text that the event adds. Throws WritingProblemException for an answer that is no use.</summary>
    string? Read(ServerEvent ev);
    /// <summary>The provider said that the answer is whole.</summary>
    bool IsWhole { get; }
}

public enum ThinkingMode
{
    Unsaid,
    Off,
    Level
}

public readonly record struct ThinkingConfig(ThinkingMode Mode, string? LevelName = null)
{
    public static ThinkingConfig Unsaid => new(ThinkingMode.Unsaid);
    public static ThinkingConfig Off => new(ThinkingMode.Off);
    public static ThinkingConfig Level(string level) => new(ThinkingMode.Level, level);
}

/// <summary>The models that refused the field for their thinking. Lives as long as the process.</summary>
public sealed class ThinkingMemory
{
    private readonly object _lock = new();
    private readonly HashSet<string> _refused = new(StringComparer.Ordinal);

    public bool HasRefused(string model)
    {
        lock (_lock) return _refused.Contains(model);
    }

    public void Refuse(string model)
    {
        lock (_lock) _refused.Add(model);
    }
}

public static class Asking
{
    /// <summary>
    /// Runs one question: the request, a second one without the thinking field when the model refuses it on 400,
    /// and the SSE events of the answer.
    /// </summary>
    public static async IAsyncEnumerable<string> StreamAsync(
        string model,
        ThinkingConfig thinking,
        ThinkingMemory memory,
        IModelTransport transport,
        IAnswerEvents events,
        Func<ThinkingConfig, ModelRequest> buildRequest,
        Func<int, IReadOnlyDictionary<string, string>, JsonNode?, WritingProblem> mapProblem,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        IAsyncEnumerator<byte[]>? bodyEnumerator = null;
        try
        {
            var field = memory.HasRefused(model) ? ThinkingConfig.Unsaid : thinking;
            var reply = await transport.SendAsync(buildRequest(field), cancellationToken);
            if (reply.Status != 200)
            {
                var body = await reply.ReadJsonAsync(cancellationToken);
                if (reply.Status == 400 && field != ThinkingConfig.Unsaid && NamesThinking(body))
                {
                    reply = await transport.SendAsync(buildRequest(ThinkingConfig.Unsaid), cancellationToken);
                    if (reply.Status == 200)
                        memory.Refuse(model);
                    else
                        body = await reply.ReadJsonAsync(cancellationToken);
                }
                if (reply.Status != 200)
                    throw mapProblem(reply.Status, reply.Headers, body).ToException();
            }

            var parser = new ServerEventParser();
            bodyEnumerator = reply.Body.GetAsyncEnumerator(cancellationToken);
            while (true)
            {
                bool moved;
                try
                {
                    moved = await bodyEnumerator.MoveNextAsync();
                }
                catch (Exception ex)
                {
                    if (cancellationToken.IsCancellationRequested || ex is OperationCanceledException)
                        throw new OperationCanceledException(cancellationToken);
                    throw transport.Told(ex);
                }
                if (!moved) break;

                foreach (var ev in parser.Feed(bodyEnumerator.Current))
                {
                    var text = events.Read(ev);
                    if (!string.IsNullOrEmpty(text))
                        yield return text;
                }
            }

            cancellationToken.ThrowIfCancellationRequested();
            if (!events.IsWhole)
                throw WritingProblem.BadAnswer().ToException();
        }
        finally
        {
            if (bodyEnumerator is not null)
                await bodyEnumerator.DisposeAsync();
        }
    }

    private static bool NamesThinking(JsonNode? body)
    {
        var err = body?["error"];
        var msg = err?["message"]?.GetValue<string>()?.ToLowerInvariant() ?? "";
        var param = err?["param"]?.GetValue<string>()?.ToLowerInvariant() ?? "";
        var words = $"{msg} {param}";
        return words.Contains("thinking", StringComparison.Ordinal)
            || words.Contains("effort", StringComparison.Ordinal)
            || words.Contains("reasoning", StringComparison.Ordinal);
    }

    /// <summary>Serializes a JsonNode with recursively sorted object keys (providers write answers in schema key order).</summary>
    public static byte[] SerializeSortedUtf8(JsonNode node)
    {
        using var ms = new MemoryStream();
        using (var writer = new Utf8JsonWriter(ms))
        {
            WriteSorted(writer, node);
        }
        return ms.ToArray();
    }

    private static void WriteSorted(Utf8JsonWriter writer, JsonNode? node)
    {
        switch (node)
        {
            case null:
                writer.WriteNullValue();
                break;
            case JsonObject obj:
                writer.WriteStartObject();
                foreach (var kv in obj.OrderBy(p => p.Key, StringComparer.Ordinal))
                {
                    writer.WritePropertyName(kv.Key);
                    WriteSorted(writer, kv.Value);
                }
                writer.WriteEndObject();
                break;
            case JsonArray arr:
                writer.WriteStartArray();
                foreach (var item in arr)
                    WriteSorted(writer, item);
                writer.WriteEndArray();
                break;
            default:
                node.WriteTo(writer);
                break;
        }
    }
}
