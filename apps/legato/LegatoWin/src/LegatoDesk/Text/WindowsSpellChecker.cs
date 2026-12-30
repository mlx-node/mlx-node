using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
using LegatoCore.Check;
using LegatoCore.Model;
using LegatoCore.Text;
using LegatoDesk.Native;

namespace LegatoDesk;

/// <summary>
/// Implements <see cref="LegatoCore.Check.ISpellChecker"/> using the built-in Windows Spell Checking API
/// (<c>ISpellCheckerFactory</c> / <c>ISpellChecker</c> COM interfaces).
/// Gracefully returns empty results if a language pack is not installed.
/// </summary>
public sealed class WindowsSpellChecker : LegatoCore.Check.ISpellChecker, IDisposable
{
    private static readonly Dictionary<string, string[]> DefaultRegions = new(StringComparer.OrdinalIgnoreCase)
    {
        ["en"] = ["en-US", "en-GB", "en-CA", "en-AU", "en-IN"],
        ["de"] = ["de-DE", "de-AT", "de-CH"],
        ["fr"] = ["fr-FR", "fr-CA", "fr-CH", "fr-BE"],
        ["es"] = ["es-ES", "es-MX", "es-US", "es-AR"],
        ["it"] = ["it-IT"],
        ["pt"] = ["pt-BR", "pt-PT"],
        ["nl"] = ["nl-NL", "nl-BE"],
        ["pl"] = ["pl-PL"],
        ["ru"] = ["ru-RU"],
        ["sv"] = ["sv-SE"],
        ["da"] = ["da-DK"],
        ["nb"] = ["nb-NO"],
        ["fi"] = ["fi-FI"],
        ["cs"] = ["cs-CZ"],
        ["sk"] = ["sk-SK"],
        ["hr"] = ["hr-HR"],
        ["hu"] = ["hu-HU"],
        ["ro"] = ["ro-RO"],
        ["tr"] = ["tr-TR"],
        ["uk"] = ["uk-UA"],
        ["bg"] = ["bg-BG"],
        ["ca"] = ["ca-ES"],
        ["el"] = ["el-GR"],
        ["he"] = ["he-IL"],
        ["ar"] = ["ar-SA", "ar-EG"],
        ["hi"] = ["hi-IN"],
        ["id"] = ["id-ID"],
        ["ms"] = ["ms-MY"],
        ["vi"] = ["vi-VN"]
    };

    private readonly object _lock = new();
    private readonly Dictionary<string, Native.ISpellChecker?> _checkers = new(StringComparer.OrdinalIgnoreCase);
    private ISpellCheckerFactory? _factory;
    private IReadOnlyList<string>? _supportedLanguages;
    private bool _factoryFailed;
    private bool _disposed;

    public IReadOnlyList<WordFix> Fixes(string text, string language, EnglishVariant english)
    {
        if (string.IsNullOrWhiteSpace(text)) return [];

        lock (_lock)
        {
            if (_disposed) return [];
            var checker = ResolveCheckerLocked(language, english);
            if (checker is null) return [];

            var fixes = new List<WordFix>();
            IEnumSpellingError? errors = null;
            try
            {
                errors = checker.Check(text);
                while (errors.Next(out var error) == 0 && error is not null)
                {
                    try
                    {
                        var start = (int)error.StartIndex;
                        var length = (int)error.Length;
                        if (start < 0 || length <= 0 || start + length > text.Length)
                            continue;

                        var action = error.CorrectiveAction;
                        string? replacement = null;

                        if (action == CorrectiveAction.Replace)
                        {
                            replacement = error.Replacement;
                        }
                        else if (action == CorrectiveAction.GetSuggestions)
                        {
                            var word = text.Substring(start, length);
                            replacement = FirstSuggestion(checker, word);
                        }
                        else if (action == CorrectiveAction.Delete)
                        {
                            replacement = "";
                        }

                        if (!string.IsNullOrEmpty(replacement))
                            fixes.Add(new WordFix(new TextRange(start, length), replacement));
                    }
                    finally
                    {
                        ComHelpers.SafeRelease(error);
                    }
                }
            }
            catch
            {
                // Spell check is best-effort; never crash on COM failure.
            }
            finally
            {
                ComHelpers.SafeRelease(errors);
            }

            return fixes;
        }
    }

    /// <summary>Returns true if the Windows dictionary recognizes <paramref name="word"/> in <paramref name="language"/>.</summary>
    public bool IsKnownWord(string word, string language)
    {
        if (string.IsNullOrWhiteSpace(word)) return false;

        lock (_lock)
        {
            if (_disposed) return false;
            var checker = ResolveCheckerLocked(language, EnglishVariant.Any);
            if (checker is null) return false;

            IEnumSpellingError? errors = null;
            try
            {
                errors = checker.Check(word);
                if (errors.Next(out var error) == 0 && error is not null)
                {
                    ComHelpers.SafeRelease(error);
                    return false;
                }
                return true;
            }
            catch
            {
                return false;
            }
            finally
            {
                ComHelpers.SafeRelease(errors);
            }
        }
    }

    private Native.ISpellChecker? ResolveCheckerLocked(string language, EnglishVariant english)
    {
        var cacheKey = $"{language}|{english}";
        if (_checkers.TryGetValue(cacheKey, out var cached))
            return cached;

        var factory = EnsureFactoryLocked();
        if (factory is null) return null;

        Native.ISpellChecker? checker = null;
        foreach (var candidate in BuildCandidates(language, english))
        {
            if (TryCreateChecker(factory, candidate, out checker))
                break;
        }

        if (checker is null)
        {
            var targetBase = Languages.Base(language);
            foreach (var supported in GetSupportedLanguagesLocked(factory))
            {
                if (Languages.IsSame(supported, targetBase) && TryCreateChecker(factory, supported, out checker))
                    break;
            }
        }

        _checkers[cacheKey] = checker;
        return checker;
    }

    private static bool TryCreateChecker(ISpellCheckerFactory factory, string tag, out Native.ISpellChecker? checker)
    {
        checker = null;
        try
        {
            if (factory.IsSupported(tag) != 0)
            {
                checker = factory.CreateSpellChecker(tag);
                return checker is not null;
            }
        }
        catch
        {
            // Language not supported or COM error.
        }
        return false;
    }

    private static IEnumerable<string> BuildCandidates(string language, EnglishVariant english)
    {
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        if (Languages.IsSame(language, "en"))
        {
            var preferred = english switch
            {
                EnglishVariant.American => "en-US",
                EnglishVariant.British => "en-GB",
                EnglishVariant.Canadian => "en-CA",
                EnglishVariant.Australian => "en-AU",
                EnglishVariant.Indian => "en-IN",
                _ => null
            };
            if (preferred is not null && seen.Add(preferred)) yield return preferred;
        }

        if (!string.IsNullOrWhiteSpace(language) && seen.Add(language))
            yield return language;

        var baseLang = Languages.Base(language);
        if (DefaultRegions.TryGetValue(baseLang, out var regions))
        {
            foreach (var region in regions)
            {
                if (seen.Add(region)) yield return region;
            }
        }

        if (!string.IsNullOrWhiteSpace(baseLang) && seen.Add(baseLang))
            yield return baseLang;
    }

    private ISpellCheckerFactory? EnsureFactoryLocked()
    {
        if (_factory is not null) return _factory;
        if (_factoryFailed) return null;

        try
        {
            _factory = (ISpellCheckerFactory)new SpellCheckerFactoryClass();
            return _factory;
        }
        catch
        {
            _factoryFailed = true;
            return null;
        }
    }

    private IReadOnlyList<string> GetSupportedLanguagesLocked(ISpellCheckerFactory factory)
    {
        if (_supportedLanguages is not null) return _supportedLanguages;
        var list = new List<string>();
        IEnumString? enumerator = null;
        try
        {
            enumerator = factory.SupportedLanguages;
            var buffer = new string[1];
            while (enumerator.Next(1, buffer, 0) == 0 && !string.IsNullOrEmpty(buffer[0]))
                list.Add(buffer[0]);
        }
        catch
        {
            // Ignore enumeration errors.
        }
        finally
        {
            ComHelpers.SafeRelease(enumerator);
        }

        _supportedLanguages = list;
        return list;
    }

    private static string? FirstSuggestion(Native.ISpellChecker checker, string word)
    {
        IEnumString? suggestions = null;
        try
        {
            suggestions = checker.Suggest(word);
            var buffer = new string[1];
            return suggestions.Next(1, buffer, 0) == 0 ? buffer[0] : null;
        }
        catch
        {
            return null;
        }
        finally
        {
            ComHelpers.SafeRelease(suggestions);
        }
    }

    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposed) return;
            _disposed = true;
            foreach (var checker in _checkers.Values)
                ComHelpers.SafeRelease(checker);
            _checkers.Clear();
            ComHelpers.SafeRelease(_factory);
            _factory = null;
        }
    }
}
