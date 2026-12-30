using System.Text.Json;
using System.Text.Json.Serialization;

namespace LegatoCore.Model;

/// <summary>Where the model is.</summary>
[JsonConverter(typeof(ProviderJsonConverter))]
public enum Provider
{
    /// <summary>The person's own computer with the Portato app.</summary>
    Portato,
    Claude,
    OpenAI,
    Gemini
}

public static class ProviderExtensions
{
    public static string ToRawValue(this Provider provider) => provider switch
    {
        Provider.Portato => "portato",
        Provider.Claude => "claude",
        Provider.OpenAI => "openAI",
        Provider.Gemini => "gemini",
        _ => throw new ArgumentOutOfRangeException(nameof(provider), provider, null)
    };

    public static bool TryParse(string? raw, out Provider provider)
    {
        switch (raw)
        {
            case "portato":
                provider = Provider.Portato;
                return true;
            case "claude":
                provider = Provider.Claude;
                return true;
            case "openAI":
                provider = Provider.OpenAI;
                return true;
            case "gemini":
                provider = Provider.Gemini;
                return true;
            default:
                provider = default;
                return false;
        }
    }

    public static bool NeedsKey(this Provider provider) => provider != Provider.Portato;

    public static IReadOnlyList<Provider> All { get; } =
        [Provider.Portato, Provider.Claude, Provider.OpenAI, Provider.Gemini];
}

public sealed class ProviderJsonConverter : JsonConverter<Provider>
{
    public override Provider Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.String && ProviderExtensions.TryParse(reader.GetString(), out var value))
            return value;
        throw new JsonException($"Invalid provider value: {reader.GetString()}");
    }

    public override void Write(Utf8JsonWriter writer, Provider value, JsonSerializerOptions options) =>
        writer.WriteStringValue(value.ToRawValue());
}

/// <summary>The models of one provider. Null: the default, which is the model of the computer for Provider.Portato.</summary>
[JsonConverter(typeof(ModelChoiceJsonConverter))]
public sealed record ModelChoice(string? Check = null, string? Rewrite = null);

public sealed class ModelChoiceJsonConverter : JsonConverter<ModelChoice>
{
    public override ModelChoice Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType != JsonTokenType.StartObject)
            throw new JsonException("Expected object for ModelChoice.");
        string? check = null;
        string? rewrite = null;
        while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
        {
            if (reader.TokenType != JsonTokenType.PropertyName) continue;
            var prop = reader.GetString();
            reader.Read();
            switch (prop)
            {
                case "check":
                    check = LossyJson.ReadOptionalString(ref reader);
                    break;
                case "rewrite":
                    rewrite = LossyJson.ReadOptionalString(ref reader);
                    break;
                default:
                    reader.Skip();
                    break;
            }
        }
        return new ModelChoice(check, rewrite);
    }

    public override void Write(Utf8JsonWriter writer, ModelChoice value, JsonSerializerOptions options)
    {
        writer.WriteStartObject();
        if (value.Check is not null) writer.WriteString("check", value.Check);
        if (value.Rewrite is not null) writer.WriteString("rewrite", value.Rewrite);
        writer.WriteEndObject();
    }
}

[JsonConverter(typeof(LowerCamelEnumConverter<CheckLevel>))]
public enum CheckLevel
{
    /// <summary>Mistakes only.</summary>
    Standard,
    /// <summary>Also a clearer wording for a sentence that is hard to follow.</summary>
    Thorough
}

[JsonConverter(typeof(LowerCamelEnumConverter<EnglishVariant>))]
public enum EnglishVariant
{
    /// <summary>As the person writes.</summary>
    Any,
    American,
    British,
    Canadian,
    Australian,
    Indian
}

public static class EnglishVariantExtensions
{
    public static string? PromptName(this EnglishVariant variant) => variant switch
    {
        EnglishVariant.Any => null,
        EnglishVariant.American => "American English",
        EnglishVariant.British => "British English",
        EnglishVariant.Canadian => "Canadian English",
        EnglishVariant.Australian => "Australian English",
        EnglishVariant.Indian => "Indian English",
        _ => null
    };
}

[JsonConverter(typeof(LowerCamelEnumConverter<KeyboardLayout>))]
public enum KeyboardLayout
{
    Qwerty,
    Qwertz,
    Azerty,
    Spanish
}

[JsonConverter(typeof(KeyboardSettingsJsonConverter))]
public sealed record KeyboardSettings(
    KeyboardLayout Layout = KeyboardLayout.Qwerty,
    bool CorrectsWords = true,
    bool Capitalizes = true,
    bool DoubleSpaceIsPeriod = true,
    bool ShowsKeyPreview = true,
    bool Haptics = true,
    bool Clicks = true);

public sealed class KeyboardSettingsJsonConverter : JsonConverter<KeyboardSettings>
{
    public override KeyboardSettings Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType != JsonTokenType.StartObject)
            throw new JsonException("Expected object for KeyboardSettings.");
        var result = new KeyboardSettings();
        while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
        {
            if (reader.TokenType != JsonTokenType.PropertyName) continue;
            var prop = reader.GetString();
            reader.Read();
            result = prop switch
            {
                "layout" => result with { Layout = LossyJson.ReadValue(ref reader, result.Layout, options) },
                "correctsWords" => result with { CorrectsWords = LossyJson.ReadBool(ref reader, result.CorrectsWords) },
                "capitalizes" => result with { Capitalizes = LossyJson.ReadBool(ref reader, result.Capitalizes) },
                "doubleSpaceIsPeriod" => result with { DoubleSpaceIsPeriod = LossyJson.ReadBool(ref reader, result.DoubleSpaceIsPeriod) },
                "showsKeyPreview" => result with { ShowsKeyPreview = LossyJson.ReadBool(ref reader, result.ShowsKeyPreview) },
                "haptics" => result with { Haptics = LossyJson.ReadBool(ref reader, result.Haptics) },
                "clicks" => result with { Clicks = LossyJson.ReadBool(ref reader, result.Clicks) },
                _ => LossyJson.SkipAndReturn(ref reader, result)
            };
        }
        return result;
    }

    public override void Write(Utf8JsonWriter writer, KeyboardSettings value, JsonSerializerOptions options)
    {
        writer.WriteStartObject();
        writer.WritePropertyName("layout");
        JsonSerializer.Serialize(writer, value.Layout, options);
        writer.WriteBoolean("correctsWords", value.CorrectsWords);
        writer.WriteBoolean("capitalizes", value.Capitalizes);
        writer.WriteBoolean("doubleSpaceIsPeriod", value.DoubleSpaceIsPeriod);
        writer.WriteBoolean("showsKeyPreview", value.ShowsKeyPreview);
        writer.WriteBoolean("haptics", value.Haptics);
        writer.WriteBoolean("clicks", value.Clicks);
        writer.WriteEndObject();
    }
}

[JsonConverter(typeof(LowerCamelEnumConverter<PillStyle>))]
public enum PillStyle
{
    Color,
    Plain
}

public sealed record ExcludedApp(
    [property: JsonPropertyName("id")] string Id,
    [property: JsonPropertyName("name")] string Name);

/// <summary>Win32 modifier flags matching RegisterHotKey (MOD_ALT, MOD_CONTROL, MOD_SHIFT, MOD_WIN).</summary>
[Flags]
public enum KeyModifiers : uint
{
    None = 0x0000,
    Alt = 0x0001,
    Control = 0x0002,
    Shift = 0x0004,
    Win = 0x0008
}

/// <summary>A key with its modifiers (Win32 virtual key code and modifier bitmask).</summary>
public sealed record KeyShortcut(
    [property: JsonPropertyName("keyCode")] uint KeyCode,
    [property: JsonPropertyName("modifiers")] uint Modifiers);

/// <summary>Global shortcuts. Null: no shortcut.</summary>
[JsonConverter(typeof(ShortcutsJsonConverter))]
public sealed record Shortcuts(KeyShortcut? Open, KeyShortcut? ScreenText)
{
    /// <summary>Ctrl+Alt+L (VK_L = 0x4C, MOD_ALT | MOD_CONTROL = 0x0003).</summary>
    public static KeyShortcut OpenStandard { get; } = new(0x4C, (uint)(KeyModifiers.Control | KeyModifiers.Alt));

    /// <summary>Ctrl+Alt+O (VK_O = 0x4F, MOD_ALT | MOD_CONTROL = 0x0003).</summary>
    public static KeyShortcut ScreenTextStandard { get; } = new(0x4F, (uint)(KeyModifiers.Control | KeyModifiers.Alt));

    public Shortcuts() : this(OpenStandard, ScreenTextStandard) { }

    public KeyShortcut? this[ShortcutName name] => name == ShortcutName.Open ? Open : ScreenText;

    public Shortcuts With(ShortcutName name, KeyShortcut? keys) =>
        name == ShortcutName.Open ? this with { Open = keys } : this with { ScreenText = keys };

    public static KeyShortcut Standard(ShortcutName name) =>
        name == ShortcutName.Open ? OpenStandard : ScreenTextStandard;
}

public sealed class ShortcutsJsonConverter : JsonConverter<Shortcuts>
{
    public override Shortcuts Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType != JsonTokenType.StartObject)
            throw new JsonException("Expected object for Shortcuts.");
        // An absent one was removed by the person.
        KeyShortcut? open = null;
        KeyShortcut? screenText = null;
        while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
        {
            if (reader.TokenType != JsonTokenType.PropertyName) continue;
            var prop = reader.GetString();
            reader.Read();
            switch (prop)
            {
                case "open":
                    open = LossyJson.ReadOptional<KeyShortcut>(ref reader, options);
                    break;
                case "screenText":
                    screenText = LossyJson.ReadOptional<KeyShortcut>(ref reader, options);
                    break;
                default:
                    reader.Skip();
                    break;
            }
        }
        return new Shortcuts(open, screenText);
    }

    public override void Write(Utf8JsonWriter writer, Shortcuts value, JsonSerializerOptions options)
    {
        writer.WriteStartObject();
        if (value.Open is not null)
        {
            writer.WritePropertyName("open");
            JsonSerializer.Serialize(writer, value.Open, options);
        }
        if (value.ScreenText is not null)
        {
            writer.WritePropertyName("screenText");
            JsonSerializer.Serialize(writer, value.ScreenText, options);
        }
        writer.WriteEndObject();
    }
}

[JsonConverter(typeof(LowerCamelEnumConverter<VoiceSource>))]
public enum VoiceSource
{
    System,
    Gemini
}

[JsonConverter(typeof(LowerCamelEnumConverter<VoiceSpeed>))]
public enum VoiceSpeed
{
    Slow,
    Normal,
    Fast,
    Faster
}

[JsonConverter(typeof(VoiceSettingsJsonConverter))]
public sealed record VoiceSettings
{
    public VoiceSource Source { get; init; } = VoiceSource.System;
    public VoiceSpeed Speed { get; init; } = VoiceSpeed.Normal;
    /// <summary>The picked system voice of a language, by base language tag.</summary>
    public IReadOnlyDictionary<string, string> SystemVoices { get; init; } = new Dictionary<string, string>();
    public string GeminiVoice { get; init; } = "Kore";

    public bool Equals(VoiceSettings? other)
    {
        if (ReferenceEquals(this, other)) return true;
        if (other is null) return false;
        return Source == other.Source
            && Speed == other.Speed
            && GeminiVoice == other.GeminiVoice
            && DictionariesEqual(SystemVoices, other.SystemVoices);
    }

    public override int GetHashCode()
    {
        var hash = new HashCode();
        hash.Add(Source);
        hash.Add(Speed);
        hash.Add(GeminiVoice);
        hash.Add(SystemVoices.Count);
        return hash.ToHashCode();
    }

    internal static bool DictionariesEqual<TValue>(
        IReadOnlyDictionary<string, TValue> a,
        IReadOnlyDictionary<string, TValue> b)
    {
        if (a.Count != b.Count) return false;
        var cmp = EqualityComparer<TValue>.Default;
        foreach (var (k, v) in a)
        {
            if (!b.TryGetValue(k, out var bv) || !cmp.Equals(v, bv)) return false;
        }
        return true;
    }
}

public sealed class VoiceSettingsJsonConverter : JsonConverter<VoiceSettings>
{
    public override VoiceSettings Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType != JsonTokenType.StartObject)
            throw new JsonException("Expected object for VoiceSettings.");
        var result = new VoiceSettings();
        while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
        {
            if (reader.TokenType != JsonTokenType.PropertyName) continue;
            var prop = reader.GetString();
            reader.Read();
            result = prop switch
            {
                "source" => result with { Source = LossyJson.ReadValue(ref reader, result.Source, options) },
                "speed" => result with { Speed = LossyJson.ReadValue(ref reader, result.Speed, options) },
                "systemVoices" => result with { SystemVoices = LossyJson.ReadTable<string>(ref reader, options) ?? result.SystemVoices },
                "geminiVoice" => result with { GeminiVoice = LossyJson.ReadOptionalString(ref reader) ?? result.GeminiVoice },
                _ => LossyJson.SkipAndReturn(ref reader, result)
            };
        }
        return result;
    }

    public override void Write(Utf8JsonWriter writer, VoiceSettings value, JsonSerializerOptions options)
    {
        writer.WriteStartObject();
        writer.WritePropertyName("source");
        JsonSerializer.Serialize(writer, value.Source, options);
        writer.WritePropertyName("speed");
        JsonSerializer.Serialize(writer, value.Speed, options);
        writer.WritePropertyName("systemVoices");
        JsonSerializer.Serialize(writer, value.SystemVoices, options);
        writer.WriteString("geminiVoice", value.GeminiVoice);
        writer.WriteEndObject();
    }
}

/// <summary>Desktop app settings (mirrors MacSettings in LegatoKit).</summary>
[JsonConverter(typeof(DeskSettingsJsonConverter))]
public sealed record DeskSettings
{
    public bool ShowsPill { get; init; } = true;
    /// <summary>Seconds: 0, 0.5 or 1.</summary>
    public double PillDelay { get; init; } = 0;
    public PillStyle PillStyle { get; init; } = PillStyle.Color;
    public bool PillShowsNames { get; init; } = true;
    /// <summary>The actions in the pill, by id, at most three. An id with no action has no place.</summary>
    public IReadOnlyList<string> PillActions { get; init; } = ["translate", "explain", "improve"];
    public Shortcuts Shortcuts { get; init; } = new();
    /// <summary>Ctrl+C twice opens the panel with the copied text.</summary>
    public bool OpensOnDoubleCopy { get; init; } = false;
    /// <summary>The apps where Legato does nothing by itself.</summary>
    public IReadOnlyList<ExcludedApp> ExcludedApps { get; init; } = [];
    /// <summary>Steps from the normal size of the text in the panel, -3 to 6.</summary>
    public int TextSize { get; init; } = 0;
    /// <summary>A text in WritingSettings.TranslateTo goes to WritingSettings.TranslateBack.</summary>
    public bool TurnsBack { get; init; } = true;
    /// <summary>The languages picked in the panel, the last one first, at most six.</summary>
    public IReadOnlyList<string> RecentLanguages { get; init; } = [];
    public bool Compares { get; init; } = false;
    /// <summary>At most three.</summary>
    public IReadOnlyList<EnginePick> ComparesWith { get; init; } = [];
    public bool CopiesScreenText { get; init; } = false;
    public VoiceSettings Voice { get; init; } = new();
    public bool FinishedSetup { get; init; } = false;

    public bool Equals(DeskSettings? other)
    {
        if (ReferenceEquals(this, other)) return true;
        if (other is null) return false;
        return ShowsPill == other.ShowsPill
            && PillDelay.Equals(other.PillDelay)
            && PillStyle == other.PillStyle
            && PillShowsNames == other.PillShowsNames
            && PillActions.SequenceEqual(other.PillActions)
            && Shortcuts == other.Shortcuts
            && OpensOnDoubleCopy == other.OpensOnDoubleCopy
            && ExcludedApps.SequenceEqual(other.ExcludedApps)
            && TextSize == other.TextSize
            && TurnsBack == other.TurnsBack
            && RecentLanguages.SequenceEqual(other.RecentLanguages)
            && Compares == other.Compares
            && ComparesWith.SequenceEqual(other.ComparesWith)
            && CopiesScreenText == other.CopiesScreenText
            && Voice == other.Voice
            && FinishedSetup == other.FinishedSetup;
    }

    public override int GetHashCode()
    {
        var hash = new HashCode();
        hash.Add(ShowsPill);
        hash.Add(PillDelay);
        hash.Add(PillStyle);
        hash.Add(PillShowsNames);
        hash.Add(PillActions.Count);
        hash.Add(Shortcuts);
        hash.Add(OpensOnDoubleCopy);
        hash.Add(TextSize);
        hash.Add(TurnsBack);
        hash.Add(Compares);
        hash.Add(CopiesScreenText);
        hash.Add(Voice);
        hash.Add(FinishedSetup);
        return hash.ToHashCode();
    }
}

public sealed class DeskSettingsJsonConverter : JsonConverter<DeskSettings>
{
    public override DeskSettings Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType != JsonTokenType.StartObject)
            throw new JsonException("Expected object for DeskSettings.");
        var result = new DeskSettings();
        while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
        {
            if (reader.TokenType != JsonTokenType.PropertyName) continue;
            var prop = reader.GetString();
            reader.Read();
            result = prop switch
            {
                "showsPill" => result with { ShowsPill = LossyJson.ReadBool(ref reader, result.ShowsPill) },
                "pillDelay" => result with { PillDelay = LossyJson.ReadDouble(ref reader, result.PillDelay) },
                "pillStyle" => result with { PillStyle = LossyJson.ReadValue(ref reader, result.PillStyle, options) },
                "pillShowsNames" => result with { PillShowsNames = LossyJson.ReadBool(ref reader, result.PillShowsNames) },
                "pillActions" => result with { PillActions = LossyJson.ReadList<string>(ref reader, options) ?? result.PillActions },
                "shortcuts" => result with { Shortcuts = LossyJson.ReadValue(ref reader, result.Shortcuts, options) },
                "opensOnDoubleCopy" => result with { OpensOnDoubleCopy = LossyJson.ReadBool(ref reader, result.OpensOnDoubleCopy) },
                "excludedApps" => result with { ExcludedApps = LossyJson.ReadList<ExcludedApp>(ref reader, options) ?? result.ExcludedApps },
                "textSize" => result with { TextSize = Math.Clamp(LossyJson.ReadInt(ref reader, result.TextSize), -3, 6) },
                "turnsBack" => result with { TurnsBack = LossyJson.ReadBool(ref reader, result.TurnsBack) },
                "recentLanguages" => result with { RecentLanguages = LossyJson.ReadList<string>(ref reader, options) ?? result.RecentLanguages },
                "compares" => result with { Compares = LossyJson.ReadBool(ref reader, result.Compares) },
                "comparesWith" => result with { ComparesWith = LossyJson.ReadList<EnginePick>(ref reader, options) ?? result.ComparesWith },
                "copiesScreenText" => result with { CopiesScreenText = LossyJson.ReadBool(ref reader, result.CopiesScreenText) },
                "voice" => result with { Voice = LossyJson.ReadValue(ref reader, result.Voice, options) },
                "finishedSetup" => result with { FinishedSetup = LossyJson.ReadBool(ref reader, result.FinishedSetup) },
                _ => LossyJson.SkipAndReturn(ref reader, result)
            };
        }
        return result;
    }

    public override void Write(Utf8JsonWriter writer, DeskSettings value, JsonSerializerOptions options)
    {
        writer.WriteStartObject();
        writer.WriteBoolean("showsPill", value.ShowsPill);
        writer.WriteNumber("pillDelay", value.PillDelay);
        writer.WritePropertyName("pillStyle");
        JsonSerializer.Serialize(writer, value.PillStyle, options);
        writer.WriteBoolean("pillShowsNames", value.PillShowsNames);
        writer.WritePropertyName("pillActions");
        JsonSerializer.Serialize(writer, value.PillActions, options);
        writer.WritePropertyName("shortcuts");
        JsonSerializer.Serialize(writer, value.Shortcuts, options);
        writer.WriteBoolean("opensOnDoubleCopy", value.OpensOnDoubleCopy);
        writer.WritePropertyName("excludedApps");
        JsonSerializer.Serialize(writer, value.ExcludedApps, options);
        writer.WriteNumber("textSize", value.TextSize);
        writer.WriteBoolean("turnsBack", value.TurnsBack);
        writer.WritePropertyName("recentLanguages");
        JsonSerializer.Serialize(writer, value.RecentLanguages, options);
        writer.WriteBoolean("compares", value.Compares);
        writer.WritePropertyName("comparesWith");
        JsonSerializer.Serialize(writer, value.ComparesWith, options);
        writer.WriteBoolean("copiesScreenText", value.CopiesScreenText);
        writer.WritePropertyName("voice");
        JsonSerializer.Serialize(writer, value.Voice, options);
        writer.WriteBoolean("finishedSetup", value.FinishedSetup);
        writer.WriteEndObject();
    }
}

/// <summary>Everything that a person can change. It has no secret: ISecretVault keeps the keys.</summary>
[JsonConverter(typeof(WritingSettingsJsonConverter))]
public sealed record WritingSettings
{
    /// <summary>Null until the person picked one.</summary>
    public Provider? Provider { get; init; }
    /// <summary>The paired computer (PairedHost.Id) or LocalPortato.HostId of Provider.Portato.</summary>
    public string? HostId { get; init; }
    public IReadOnlyDictionary<string, ModelChoice> Models { get; init; } = new Dictionary<string, ModelChoice>();
    /// <summary>The providers that the person allowed to get their text, and when.</summary>
    public IReadOnlyDictionary<string, DateTimeOffset> Consents { get; init; } = new Dictionary<string, DateTimeOffset>();
    public bool ChecksWhileTyping { get; init; } = true;
    public CheckLevel Level { get; init; } = CheckLevel.Standard;
    public EnglishVariant English { get; init; } = EnglishVariant.Any;
    /// <summary>The language of the reasons, as a BCP 47 tag. Null: the language of the device.</summary>
    public string? ExplainIn { get; init; }
    /// <summary>The language of Translate, as a BCP 47 tag, and the one for a text that is in it already.</summary>
    public string? TranslateTo { get; init; }
    public string? TranslateBack { get; init; }
    /// <summary>The person's own rules for each check and each action.</summary>
    public string Rules { get; init; } = "";
    public IReadOnlyList<WritingAction> Actions { get; init; } = Prompts.DefaultActions.Defaults;
    public WordList Words { get; init; } = new();
    public KeyboardSettings Keyboard { get; init; } = new();
    public DeskSettings Desk { get; init; } = new();

    public ModelChoice ChoiceFor(Provider provider) =>
        Models.TryGetValue(provider.ToRawValue(), out var choice) ? choice : new ModelChoice();

    /// <summary>A text that is in TranslateTo already goes to TranslateBack.</summary>
    public bool TurnsTranslationsBack => Desk.TurnsBack;

    public bool HasConsent(Provider provider) => Consents.ContainsKey(provider.ToRawValue());

    public bool Equals(WritingSettings? other)
    {
        if (ReferenceEquals(this, other)) return true;
        if (other is null) return false;
        return Provider == other.Provider
            && HostId == other.HostId
            && VoiceSettings.DictionariesEqual(Models, other.Models)
            && VoiceSettings.DictionariesEqual(Consents, other.Consents)
            && ChecksWhileTyping == other.ChecksWhileTyping
            && Level == other.Level
            && English == other.English
            && ExplainIn == other.ExplainIn
            && TranslateTo == other.TranslateTo
            && TranslateBack == other.TranslateBack
            && Rules == other.Rules
            && Actions.SequenceEqual(other.Actions)
            && Words == other.Words
            && Keyboard == other.Keyboard
            && Desk == other.Desk;
    }

    public override int GetHashCode()
    {
        var hash = new HashCode();
        hash.Add(Provider);
        hash.Add(HostId);
        hash.Add(Models.Count);
        hash.Add(Consents.Count);
        hash.Add(ChecksWhileTyping);
        hash.Add(Level);
        hash.Add(English);
        hash.Add(ExplainIn);
        hash.Add(TranslateTo);
        hash.Add(TranslateBack);
        hash.Add(Rules);
        hash.Add(Actions.Count);
        hash.Add(Words);
        hash.Add(Keyboard);
        hash.Add(Desk);
        return hash.ToHashCode();
    }
}

public sealed class WritingSettingsJsonConverter : JsonConverter<WritingSettings>
{
    public override WritingSettings Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType != JsonTokenType.StartObject)
            throw new JsonException("Expected object for WritingSettings.");
        var result = new WritingSettings();
        while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
        {
            if (reader.TokenType != JsonTokenType.PropertyName) continue;
            var prop = reader.GetString();
            reader.Read();
            result = prop switch
            {
                "provider" => result with { Provider = LossyJson.ReadOptionalStruct<Provider>(ref reader, options) },
                "hostId" => result with { HostId = LossyJson.ReadOptionalString(ref reader) },
                "models" => result with { Models = LossyJson.ReadTable<ModelChoice>(ref reader, options) ?? result.Models },
                "consents" => result with { Consents = LossyJson.ReadDateTable(ref reader) ?? result.Consents },
                "checksWhileTyping" => result with { ChecksWhileTyping = LossyJson.ReadBool(ref reader, result.ChecksWhileTyping) },
                "level" => result with { Level = LossyJson.ReadValue(ref reader, result.Level, options) },
                "english" => result with { English = LossyJson.ReadValue(ref reader, result.English, options) },
                "explainIn" => result with { ExplainIn = LossyJson.ReadOptionalString(ref reader) },
                "translateTo" => result with { TranslateTo = LossyJson.ReadOptionalString(ref reader) },
                "translateBack" => result with { TranslateBack = LossyJson.ReadOptionalString(ref reader) },
                "rules" => result with { Rules = LossyJson.ReadOptionalString(ref reader) ?? result.Rules },
                "actions" => result with
                {
                    Actions = LossyJson.ReadList<WritingAction>(ref reader, options) is { } list
                        ? WritingAction.WithEachBuiltin(list)
                        : result.Actions
                },
                "words" => result with { Words = LossyJson.ReadValue(ref reader, result.Words, options) },
                "keyboard" => result with { Keyboard = LossyJson.ReadValue(ref reader, result.Keyboard, options) },
                "desk" or "mac" => result with { Desk = LossyJson.ReadValue(ref reader, result.Desk, options) },
                _ => LossyJson.SkipAndReturn(ref reader, result)
            };
        }
        return result;
    }

    public override void Write(Utf8JsonWriter writer, WritingSettings value, JsonSerializerOptions options)
    {
        writer.WriteStartObject();
        if (value.Provider is { } provider)
        {
            writer.WritePropertyName("provider");
            JsonSerializer.Serialize(writer, provider, options);
        }
        if (value.HostId is not null) writer.WriteString("hostId", value.HostId);
        writer.WritePropertyName("models");
        JsonSerializer.Serialize(writer, value.Models, options);
        writer.WritePropertyName("consents");
        writer.WriteStartObject();
        foreach (var (k, v) in value.Consents)
            writer.WriteString(k, v.ToString("O"));
        writer.WriteEndObject();
        writer.WriteBoolean("checksWhileTyping", value.ChecksWhileTyping);
        writer.WritePropertyName("level");
        JsonSerializer.Serialize(writer, value.Level, options);
        writer.WritePropertyName("english");
        JsonSerializer.Serialize(writer, value.English, options);
        if (value.ExplainIn is not null) writer.WriteString("explainIn", value.ExplainIn);
        if (value.TranslateTo is not null) writer.WriteString("translateTo", value.TranslateTo);
        if (value.TranslateBack is not null) writer.WriteString("translateBack", value.TranslateBack);
        writer.WriteString("rules", value.Rules);
        writer.WritePropertyName("actions");
        JsonSerializer.Serialize(writer, value.Actions, options);
        writer.WritePropertyName("words");
        JsonSerializer.Serialize(writer, value.Words, options);
        writer.WritePropertyName("keyboard");
        JsonSerializer.Serialize(writer, value.Keyboard, options);
        writer.WritePropertyName("desk");
        JsonSerializer.Serialize(writer, value.Desk, options);
        writer.WriteEndObject();
    }
}

/// <summary>Lossy resilient JSON decoding helpers matching Swift's Lossy/KeyedDecodingContainer extensions.</summary>
internal static class LossyJson
{
    public static T SkipAndReturn<T>(ref Utf8JsonReader reader, T value)
    {
        reader.Skip();
        return value;
    }

    public static string? ReadOptionalString(ref Utf8JsonReader reader)
    {
        if (reader.TokenType == JsonTokenType.String) return reader.GetString();
        reader.Skip();
        return null;
    }

    public static bool ReadBool(ref Utf8JsonReader reader, bool fallback)
    {
        if (reader.TokenType == JsonTokenType.True) return true;
        if (reader.TokenType == JsonTokenType.False) return false;
        reader.Skip();
        return fallback;
    }

    public static int ReadInt(ref Utf8JsonReader reader, int fallback)
    {
        if (reader.TokenType == JsonTokenType.Number && reader.TryGetInt32(out var v)) return v;
        reader.Skip();
        return fallback;
    }

    public static double ReadDouble(ref Utf8JsonReader reader, double fallback)
    {
        if (reader.TokenType == JsonTokenType.Number && reader.TryGetDouble(out var v) && double.IsFinite(v)) return v;
        reader.Skip();
        return fallback;
    }

    public static T ReadValue<T>(ref Utf8JsonReader reader, T fallback, JsonSerializerOptions options)
    {
        using var doc = JsonDocument.ParseValue(ref reader);
        try
        {
            var value = doc.RootElement.Deserialize<T>(options);
            return value is not null ? value : fallback;
        }
        catch
        {
            return fallback;
        }
    }

    public static T? ReadOptional<T>(ref Utf8JsonReader reader, JsonSerializerOptions options) where T : class
    {
        if (reader.TokenType == JsonTokenType.Null) return null;
        using var doc = JsonDocument.ParseValue(ref reader);
        try
        {
            return doc.RootElement.Deserialize<T>(options);
        }
        catch
        {
            return null;
        }
    }

    public static T? ReadOptionalStruct<T>(ref Utf8JsonReader reader, JsonSerializerOptions options) where T : struct
    {
        if (reader.TokenType == JsonTokenType.Null) return null;
        using var doc = JsonDocument.ParseValue(ref reader);
        try
        {
            return doc.RootElement.Deserialize<T>(options);
        }
        catch
        {
            return null;
        }
    }

    public static List<T>? ReadList<T>(ref Utf8JsonReader reader, JsonSerializerOptions options)
    {
        if (reader.TokenType != JsonTokenType.StartArray)
        {
            reader.Skip();
            return null;
        }
        using var doc = JsonDocument.ParseValue(ref reader);
        var list = new List<T>();
        foreach (var element in doc.RootElement.EnumerateArray())
        {
            try
            {
                var item = element.Deserialize<T>(options);
                if (item is not null) list.Add(item);
            }
            catch
            {
                // Lossy: drop invalid element without losing the rest.
            }
        }
        return list;
    }

    public static Dictionary<string, T>? ReadTable<T>(ref Utf8JsonReader reader, JsonSerializerOptions options)
    {
        if (reader.TokenType != JsonTokenType.StartObject)
        {
            reader.Skip();
            return null;
        }
        using var doc = JsonDocument.ParseValue(ref reader);
        var dict = new Dictionary<string, T>();
        foreach (var prop in doc.RootElement.EnumerateObject())
        {
            try
            {
                var item = prop.Value.Deserialize<T>(options);
                if (item is not null) dict[prop.Name] = item;
            }
            catch
            {
                // Lossy: drop invalid entry without losing the rest.
            }
        }
        return dict;
    }

    public static Dictionary<string, DateTimeOffset>? ReadDateTable(ref Utf8JsonReader reader)
    {
        if (reader.TokenType != JsonTokenType.StartObject)
        {
            reader.Skip();
            return null;
        }
        using var doc = JsonDocument.ParseValue(ref reader);
        var dict = new Dictionary<string, DateTimeOffset>();
        foreach (var prop in doc.RootElement.EnumerateObject())
        {
            if (prop.Value.ValueKind == JsonValueKind.String
                && DateTimeOffset.TryParse(prop.Value.GetString(), out var dt))
            {
                dict[prop.Name] = dt;
            }
            else if (prop.Value.ValueKind == JsonValueKind.Number && prop.Value.TryGetDouble(out var swiftRef))
            {
                // Swift's JSONEncoder default Date encoding is seconds since 2001-01-01T00:00:00Z.
                var epoch2001 = new DateTimeOffset(2001, 1, 1, 0, 0, 0, TimeSpan.Zero);
                if (double.IsFinite(swiftRef))
                    dict[prop.Name] = epoch2001.AddSeconds(swiftRef);
            }
        }
        return dict;
    }
}

public sealed class LowerCamelEnumConverter<TEnum> : JsonConverter<TEnum> where TEnum : struct, Enum
{
    public override TEnum Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.String)
        {
            var s = reader.GetString();
            if (!string.IsNullOrEmpty(s) && Enum.TryParse<TEnum>(s, ignoreCase: true, out var value))
                return value;
        }
        throw new JsonException($"Invalid {typeof(TEnum).Name} value.");
    }

    public override void Write(Utf8JsonWriter writer, TEnum value, JsonSerializerOptions options)
    {
        var name = value.ToString();
        writer.WriteStringValue(char.ToLowerInvariant(name[0]) + name[1..]);
    }
}
