using LegatoCore.Model;

namespace LegatoCore.Providers;

public static class ModelNames
{
    /// <summary>A human-readable name for a provider model ID, e.g. "Claude Sonnet 5.6" for <c>claude-sonnet-5-6</c>.</summary>
    public static string PrettyName(this Provider provider, string id)
    {
        switch (provider)
        {
            case Provider.Portato:
                return id;
            case Provider.OpenAI:
                return OpenAIModel.Info(id)?.Name ?? id;
            case Provider.Claude:
            case Provider.Gemini:
                break;
        }

        var words = new List<string>();
        foreach (var part in id.Split('-', StringSplitOptions.RemoveEmptyEntries))
        {
            var isNumber = part.All(char.IsAsciiDigit);
            if (isNumber && part.Length > 4) continue;
            if (isNumber && words.Count > 0 && words[^1].All(char.IsAsciiDigit))
            {
                words[^1] = $"{words[^1]}.{part}";
            }
            else if (part == "lite" && words.Count > 0 && words[^1] == "Flash")
            {
                words[^1] = "Flash-Lite";
            }
            else
            {
                words.Add(char.ToUpperInvariant(part[0]) + part[1..]);
            }
        }
        return string.Join(' ', words);
    }

    /// <summary>The picked model, or the default that Legato takes by itself.</summary>
    public static string ModelFor(this Provider provider, PromptTask task, ModelChoice choice) =>
        (task == PromptTask.Check ? choice.Check : choice.Rewrite) ?? provider.DefaultModel(task) ?? "";

    /// <summary>Null for Portato: the computer has a model of its own.</summary>
    public static string? DefaultModel(this Provider provider, PromptTask task) => (provider, task) switch
    {
        (Provider.Portato, _) => null,
        (Provider.Claude, PromptTask.Check) => "claude-haiku-5-5",
        (Provider.Claude, PromptTask.Rewrite) => "claude-sonnet-5-6",
        (Provider.OpenAI, PromptTask.Check) => "gpt-6-luna",
        (Provider.OpenAI, PromptTask.Rewrite) => "gpt-6.1-terra",
        (Provider.Gemini, PromptTask.Check) => "gemini-3.5-flash-lite",
        (Provider.Gemini, PromptTask.Rewrite) => "gemini-helium",
        _ => null
    };
}

/// <summary>The name of an open-weight model for a person.</summary>
public static class ModelTitle
{
    /// <summary>"Qwen 4 35B-A3B" for <c>Qwen4-35B-A3B</c>, and "Hy 4 Flash" for <c>hy4-flash</c>.</summary>
    public static string Words(string baseName)
    {
        var words = new List<string>();
        var endsWithSize = false;
        var tail = baseName.Split('/', StringSplitOptions.RemoveEmptyEntries).LastOrDefault() ?? "";
        foreach (var part in tail.Split('-', StringSplitOptions.RemoveEmptyEntries))
        {
            if (IsSize(part))
            {
                if (endsWithSize) words[^1] += $"-{part.ToUpperInvariant()}";
                else words.Add(part.ToUpperInvariant());
                endsWithSize = true;
                continue;
            }
            endsWithSize = false;
            if (words.Count == 0)
                words.AddRange(Family(part));
            else
                words.Add(part.Length > 2 ? Capital(part) : part);
        }
        return words.Count == 0 ? baseName : string.Join(' ', words);
    }

    private static IEnumerable<string> Family(string word)
    {
        var idx = 0;
        while (idx < word.Length && !char.IsDigit(word[idx])) idx++;
        var name = word[..idx];
        var version = word[idx..];
        var isVersion = version.Length > 0 && version.All(c => char.IsDigit(c) || c == '.');
        return name.Length == 0 || !isVersion ? [Capital(word)] : [Capital(name), version];
    }

    private static bool IsSize(string word)
    {
        var lower = word.ToLowerInvariant();
        if (!lower.EndsWith('b') && !lower.EndsWith('m')) return false;
        var start = lower.StartsWith('a') || lower.StartsWith('e') ? 1 : 0;
        var number = lower[start..^1];
        return number.Length > 0 && char.IsDigit(number[0]) && number.All(c => char.IsDigit(c) || c == '.');
    }

    private static string Capital(string word) =>
        word.Length == 0 ? word : char.ToUpperInvariant(word[0]) + word[1..];
}

internal static class ModelList
{
    /// <summary>The two defaults first, then the order of the provider.</summary>
    public static List<ModelInfo> Sorted(IEnumerable<ModelInfo> models, Provider provider)
    {
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var defaultCheck = provider.DefaultModel(PromptTask.Check);
        var defaultRewrite = provider.DefaultModel(PromptTask.Rewrite);
        var marked = new List<ModelInfo>();
        foreach (var model in models)
        {
            if (!seen.Add(model.Id)) continue;
            marked.Add(model with
            {
                IsDefaultForChecks = model.Id == defaultCheck,
                IsDefaultForRewrites = model.Id == defaultRewrite
            });
        }
        return
        [
            .. marked.Where(m => m.IsDefaultForChecks),
            .. marked.Where(m => m.IsDefaultForRewrites && !m.IsDefaultForChecks),
            .. marked.Where(m => !m.IsDefaultForChecks && !m.IsDefaultForRewrites)
        ];
    }
}
