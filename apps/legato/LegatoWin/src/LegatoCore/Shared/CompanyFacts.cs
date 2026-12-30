using LegatoCore.Model;

namespace LegatoCore.Shared;

/// <summary>What a person needs to know about a company before it gets their text or gives them a key.</summary>
public static class CompanyFacts
{
    public const string SentWords =
        "The text that you work on, what you ask for, your rules, and your words to keep. A check also sends what " +
        "“Write it this way” puts in, such as an address for its short form.";

    public static Uri? KeyPage(this Provider provider) => provider switch
    {
        Provider.Portato => null,
        Provider.Claude => new Uri("https://platform.claude.com/settings/keys"),
        Provider.OpenAI => new Uri("https://platform.openai.com/api-keys"),
        Provider.Gemini => new Uri("https://aistudio.google.com/apikey"),
        _ => null
    };

    public static Uri? PolicyPage(this Provider provider) => provider switch
    {
        Provider.Portato => null,
        Provider.Claude => new Uri("https://privacy.claude.com/en/articles/7996866-how-long-do-you-store-my-organization-s-data"),
        Provider.OpenAI => new Uri("https://openai.com/enterprise-privacy/"),
        Provider.Gemini => new Uri("https://ai.google.dev/gemini-api/terms"),
        _ => null
    };

    public static string KeptWords(this Provider provider)
    {
        var words = $"{provider.Company()} can keep a text for some weeks, to look for abuse.";
        return provider == Provider.Claude
            ? $"{words} One that seems to break its rules can stay for years, and people there can look at it."
            : $"{words} People there can look at a text that stands out.";
    }

    public static string? FreeKeyWords(this Provider provider) =>
        provider == Provider.Gemini
            ? "Google can use the texts to improve its products, and people can read them for that. With a paid key it does not."
            : null;

    /// <summary>What is wrong with a key that the person types or pastes. Null: it can be one.</summary>
    public static string? KeyHint(this Provider provider, string key)
    {
        if (string.IsNullOrEmpty(key)) return null;
        if (key.Any(char.IsWhiteSpace)) return "A key has no space in it.";
        foreach (var other in ProviderExtensions.All)
        {
            if (other != provider && IsOwner(other, key))
                return $"This looks like a key of {other.DisplayName()}.";
        }
        return provider switch
        {
            Provider.Claude when !IsStart("sk-ant-", key) => "A key of Claude starts with sk-ant-.",
            Provider.OpenAI when !IsStart("sk-", key) => "A key of OpenAI starts with sk-.",
            _ => null
        };
    }

    public static bool CanBeKey(this Provider provider, string key) =>
        key.Length >= 20 && provider.KeyHint(key) is null;

    private static bool IsOwner(Provider provider, string key) => provider switch
    {
        Provider.Portato => false,
        Provider.Claude => key.StartsWith("sk-ant-", StringComparison.Ordinal),
        Provider.OpenAI => key.StartsWith("sk-", StringComparison.Ordinal)
            && !key.StartsWith("sk-ant-", StringComparison.Ordinal)
            && key.Length > 7,
        Provider.Gemini => key.StartsWith("AIza", StringComparison.Ordinal),
        _ => false
    };

    private static bool IsStart(string start, string key) =>
        key.StartsWith(start, StringComparison.Ordinal) || start.StartsWith(key, StringComparison.Ordinal);
}
