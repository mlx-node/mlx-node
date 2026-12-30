using System.Text.Json.Serialization;

namespace LegatoCore.Model;

/// <summary>A model for one answer, in the place of the one of the settings.</summary>
public sealed record EnginePick(
    [property: JsonPropertyName("provider")] Provider Provider,
    [property: JsonPropertyName("model")] string? Model = null)
{
    [JsonIgnore]
    public string Id => $"{Provider.ToRawValue()}/{Model ?? ""}";
}

/// <summary>What the person set for one run only.</summary>
public sealed record RunOptions(
    string? From = null,
    string? To = null,
    EnginePick? By = null,
    bool IsFromPicture = false);

/// <summary>Who gets the text of a run.</summary>
public sealed record AnswerSource(
    Provider Provider,
    string? Model = null,
    string? Build = null,
    string? Computer = null,
    bool IsByWayOfThisDevice = false);

/// <summary>A model that a person can pick.</summary>
public sealed record ModelInfo(
    string Id,
    string Name,
    string? Build = null,
    string Detail = "",
    bool IsDefaultForChecks = false,
    bool IsDefaultForRewrites = false);
