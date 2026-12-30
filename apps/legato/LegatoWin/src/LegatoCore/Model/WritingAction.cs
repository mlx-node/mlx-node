using System.Text.Json;
using System.Text.Json.Serialization;
using LegatoCore.Prompts;

namespace LegatoCore.Model;

[JsonConverter(typeof(LowerCamelEnumConverter<ActionResult>))]
public enum ActionResult
{
    /// <summary>The new text takes the place of the old one.</summary>
    Replace,
    /// <summary>The answer is about the text. It shows, and it never goes into the message.</summary>
    Note
}

/// <summary>The 11 built-in actions in exact shipping order.</summary>
public enum ActionBuiltin
{
    Improve,
    Shorten,
    Friendly,
    Formal,
    Confident,
    Simple,
    Write,
    Translate,
    Tone,
    Explain,
    Define
}

public static class ActionBuiltinExtensions
{
    public static IReadOnlyList<ActionBuiltin> All { get; } =
    [
        ActionBuiltin.Improve,
        ActionBuiltin.Shorten,
        ActionBuiltin.Friendly,
        ActionBuiltin.Formal,
        ActionBuiltin.Confident,
        ActionBuiltin.Simple,
        ActionBuiltin.Write,
        ActionBuiltin.Translate,
        ActionBuiltin.Tone,
        ActionBuiltin.Explain,
        ActionBuiltin.Define
    ];

    public static string ToRawValue(this ActionBuiltin builtin) => builtin switch
    {
        ActionBuiltin.Improve => "improve",
        ActionBuiltin.Shorten => "shorten",
        ActionBuiltin.Friendly => "friendly",
        ActionBuiltin.Formal => "formal",
        ActionBuiltin.Confident => "confident",
        ActionBuiltin.Simple => "simple",
        ActionBuiltin.Write => "write",
        ActionBuiltin.Translate => "translate",
        ActionBuiltin.Tone => "tone",
        ActionBuiltin.Explain => "explain",
        ActionBuiltin.Define => "define",
        _ => throw new ArgumentOutOfRangeException(nameof(builtin), builtin, null)
    };

    public static ActionBuiltin? FromRawValue(string? raw) => raw switch
    {
        "improve" => ActionBuiltin.Improve,
        "shorten" => ActionBuiltin.Shorten,
        "friendly" => ActionBuiltin.Friendly,
        "formal" => ActionBuiltin.Formal,
        "confident" => ActionBuiltin.Confident,
        "simple" => ActionBuiltin.Simple,
        "write" => ActionBuiltin.Write,
        "translate" => ActionBuiltin.Translate,
        "tone" => ActionBuiltin.Tone,
        "explain" => ActionBuiltin.Explain,
        "define" => ActionBuiltin.Define,
        _ => null
    };
}

/// <summary>One thing that a person can do with a text: a built-in one that they can change, or one of their own.</summary>
[JsonConverter(typeof(WritingActionJsonConverter))]
public sealed record WritingAction(
    string Id,
    string Name,
    string Symbol = "sparkles",
    string Instruction = "",
    string? Keyword = null,
    ActionResult Result = ActionResult.Replace,
    bool IsOn = true)
{
    /// <summary>Stands in an instruction for the name of the language that Translate goes to.</summary>
    public const string LanguageMark = "{language}";

    public static WritingAction Create(
        string name,
        string instruction,
        string symbol = "sparkles",
        string? keyword = null,
        ActionResult result = ActionResult.Replace,
        bool isOn = true,
        string? id = null) =>
        new(id ?? Guid.NewGuid().ToString(), name, symbol, instruction, keyword, result, isOn);

    public ActionBuiltin? Builtin => ActionBuiltinExtensions.FromRawValue(Id);

    /// <summary>For a text that the person reads and did not write. It has no place where they write.</summary>
    public bool IsForReading => Builtin is ActionBuiltin.Explain or ActionBuiltin.Define;

    /// <summary>It is on, and it says what to do. A new action has no instruction until the person writes one.</summary>
    public bool IsOffered => IsOn && !string.IsNullOrWhiteSpace(Instruction);

    /// <summary>Offered in a place where the person writes a text of their own.</summary>
    public bool IsOfferedForWriting => IsOffered && !IsForReading;

    /// <summary>A person can leave the name empty, and a button without words says nothing.</summary>
    public string ShownName => string.IsNullOrWhiteSpace(Name) ? "No name" : Name;

    /// <summary>The color of its symbol in the pill and in the lists.</summary>
    public Tone Tone => Builtin switch
    {
        ActionBuiltin.Translate => Tone.Info,
        ActionBuiltin.Explain or ActionBuiltin.Define => Tone.Violet,
        ActionBuiltin.Improve => Tone.Success,
        ActionBuiltin.Shorten => Tone.Warning,
        _ => Tone.Neutral
    };

    /// <summary>Has all that it needs to be saved.</summary>
    public bool IsWhole => !string.IsNullOrWhiteSpace(Name) && !string.IsNullOrWhiteSpace(Instruction);

    /// <summary>The action as it ships, when the person changed it. The switch in the list is not a change.</summary>
    public WritingAction? Original
    {
        get
        {
            if (Builtin is not { } builtin) return null;
            var standard = DefaultActions.Standard(builtin) with { IsOn = IsOn };
            return standard == this ? null : standard;
        }
    }

    public static IReadOnlyList<WritingAction> Defaults => DefaultActions.Defaults;

    public static WritingAction Standard(ActionBuiltin builtin) => DefaultActions.Standard(builtin);

    /// <summary><paramref name="saved"/> with the built-in actions that it does not know yet, each one after the one that ships before it.</summary>
    public static List<WritingAction> WithEachBuiltin(IEnumerable<WritingAction> saved)
    {
        var ids = new HashSet<string>(StringComparer.Ordinal);
        var actions = new List<WritingAction>();
        foreach (var item in saved)
        {
            if (ids.Add(item.Id)) actions.Add(item);
        }
        var place = 0;
        foreach (var builtin in ActionBuiltinExtensions.All)
        {
            var raw = builtin.ToRawValue();
            var known = actions.FindIndex(a => a.Id == raw);
            if (known >= 0)
            {
                place = known + 1;
            }
            else
            {
                actions.Insert(place, DefaultActions.Standard(builtin));
                place += 1;
            }
        }
        return actions;
    }
}

public sealed class WritingActionJsonConverter : JsonConverter<WritingAction>
{
    public override WritingAction Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType != JsonTokenType.StartObject)
            throw new JsonException("Expected object for WritingAction.");
        string? id = null;
        string? name = null;
        string? symbol = null;
        string? instruction = null;
        string? keyword = null;
        ActionResult? result = null;
        bool? isOn = null;

        while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
        {
            if (reader.TokenType != JsonTokenType.PropertyName) continue;
            var prop = reader.GetString();
            reader.Read();
            switch (prop)
            {
                case "id":
                    id = LossyJson.ReadOptionalString(ref reader);
                    break;
                case "name":
                    name = LossyJson.ReadOptionalString(ref reader);
                    break;
                case "symbol":
                    symbol = LossyJson.ReadOptionalString(ref reader);
                    break;
                case "instruction":
                    instruction = LossyJson.ReadOptionalString(ref reader);
                    break;
                case "keyword":
                    keyword = LossyJson.ReadOptionalString(ref reader);
                    break;
                case "result":
                    result = LossyJson.ReadOptionalStruct<ActionResult>(ref reader, options);
                    break;
                case "isOn":
                    if (reader.TokenType is JsonTokenType.True or JsonTokenType.False)
                        isOn = reader.GetBoolean();
                    else
                        reader.Skip();
                    break;
                default:
                    reader.Skip();
                    break;
            }
        }

        if (id is null) throw new JsonException("WritingAction missing id.");
        var standard = ActionBuiltinExtensions.FromRawValue(id) is { } b ? DefaultActions.Standard(b) : null;
        var resolvedInstruction = instruction ?? standard?.Instruction;
        if (resolvedInstruction is null)
            throw new JsonException("Custom WritingAction missing instruction.");

        return new WritingAction(
            Id: id,
            Name: name ?? standard?.Name ?? resolvedInstruction,
            Symbol: symbol ?? standard?.Symbol ?? "sparkles",
            Instruction: resolvedInstruction,
            Keyword: keyword,
            Result: result ?? standard?.Result ?? ActionResult.Replace,
            IsOn: isOn ?? true);
    }

    public override void Write(Utf8JsonWriter writer, WritingAction value, JsonSerializerOptions options)
    {
        writer.WriteStartObject();
        writer.WriteString("id", value.Id);
        writer.WriteString("name", value.Name);
        writer.WriteString("symbol", value.Symbol);
        writer.WriteString("instruction", value.Instruction);
        if (value.Keyword is not null) writer.WriteString("keyword", value.Keyword);
        writer.WritePropertyName("result");
        JsonSerializer.Serialize(writer, value.Result, options);
        writer.WriteBoolean("isOn", value.IsOn);
        writer.WriteEndObject();
    }
}

[JsonConverter(typeof(WordReplacementJsonConverter))]
public sealed record WordReplacement(string Id, string From, string To)
{
    public static WordReplacement Create(string from, string to, string? id = null) =>
        new(id ?? Guid.NewGuid().ToString(), from, to);
}

public sealed class WordReplacementJsonConverter : JsonConverter<WordReplacement>
{
    public override WordReplacement Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType != JsonTokenType.StartObject)
            throw new JsonException("Expected object for WordReplacement.");
        string? id = null;
        string? from = null;
        string? to = null;
        while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
        {
            if (reader.TokenType != JsonTokenType.PropertyName) continue;
            var prop = reader.GetString();
            reader.Read();
            switch (prop)
            {
                case "id":
                    id = LossyJson.ReadOptionalString(ref reader);
                    break;
                case "from":
                    from = LossyJson.ReadOptionalString(ref reader);
                    break;
                case "to":
                    to = LossyJson.ReadOptionalString(ref reader);
                    break;
                default:
                    reader.Skip();
                    break;
            }
        }
        if (from is null || to is null)
            throw new JsonException("WordReplacement missing from or to.");
        return new WordReplacement(id ?? Guid.NewGuid().ToString(), from, to);
    }

    public override void Write(Utf8JsonWriter writer, WordReplacement value, JsonSerializerOptions options)
    {
        writer.WriteStartObject();
        writer.WriteString("id", value.Id);
        writer.WriteString("from", value.From);
        writer.WriteString("to", value.To);
        writer.WriteEndObject();
    }
}

/// <summary>The words that a person cares about.</summary>
[JsonConverter(typeof(WordListJsonConverter))]
public sealed record WordList
{
    /// <summary>Names and terms that nothing changes and no check marks.</summary>
    public IReadOnlyList<string> Keep { get; init; } = [];
    public IReadOnlyList<WordReplacement> Replacements { get; init; } = [];

    public WordList() { }

    public WordList(IReadOnlyList<string> keep, IReadOnlyList<WordReplacement> replacements)
    {
        Keep = keep;
        Replacements = replacements;
    }

    public bool Equals(WordList? other)
    {
        if (ReferenceEquals(this, other)) return true;
        if (other is null) return false;
        return Keep.SequenceEqual(other.Keep) && Replacements.SequenceEqual(other.Replacements);
    }

    public override int GetHashCode() => HashCode.Combine(Keep.Count, Replacements.Count);
}

public sealed class WordListJsonConverter : JsonConverter<WordList>
{
    public override WordList Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType != JsonTokenType.StartObject)
            throw new JsonException("Expected object for WordList.");
        IReadOnlyList<string> keep = [];
        IReadOnlyList<WordReplacement> replacements = [];
        while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
        {
            if (reader.TokenType != JsonTokenType.PropertyName) continue;
            var prop = reader.GetString();
            reader.Read();
            switch (prop)
            {
                case "keep":
                    keep = LossyJson.ReadList<string>(ref reader, options) ?? [];
                    break;
                case "replacements":
                    replacements = LossyJson.ReadList<WordReplacement>(ref reader, options) ?? [];
                    break;
                default:
                    reader.Skip();
                    break;
            }
        }
        return new WordList(keep, replacements);
    }

    public override void Write(Utf8JsonWriter writer, WordList value, JsonSerializerOptions options)
    {
        writer.WriteStartObject();
        writer.WritePropertyName("keep");
        JsonSerializer.Serialize(writer, value.Keep, options);
        writer.WritePropertyName("replacements");
        JsonSerializer.Serialize(writer, value.Replacements, options);
        writer.WriteEndObject();
    }
}
