using System.Globalization;
using System.Text;
using LegatoCore.Model;

namespace LegatoCore.Text;

public sealed record LanguageChoice(string Tag, string Name);

/// <summary>The 35 languages that a picker offers, sorted by their English name.</summary>
public static class LanguageChoices
{
    private static readonly string[] SupportedTags =
    [
        "ar", "bg", "ca", "cs", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "hr", "hu", "id", "it", "ja", "ko",
        "ms", "nb", "nl", "pl", "pt-BR", "pt-PT", "ro", "ru", "sk", "sv", "th", "tr", "uk", "vi", "zh-Hans", "zh-Hant"
    ];

    public static IReadOnlyList<LanguageChoice> All { get; } = SupportedTags
        .Select(t => new LanguageChoice(t, Languages.EnglishName(t)))
        .OrderBy(c => c.Name, StringComparer.Ordinal)
        .ToArray();

    /// <summary>The tag of the list that <paramref name="tag"/> means, such as "en" for "en-US".</summary>
    public static string? Known(string tag)
    {
        if (All.Any(c => c.Tag.Equals(tag, StringComparison.OrdinalIgnoreCase)))
            return All.First(c => c.Tag.Equals(tag, StringComparison.OrdinalIgnoreCase)).Tag;

        var parsed = Languages.ParseTag(tag);
        if (parsed.Code is null) return null;

        var candidates = new List<string> { parsed.Code };
        if (parsed.Region is not null) candidates.Add($"{parsed.Code}-{parsed.Region}");
        if (parsed.Script is not null) candidates.Add($"{parsed.Code}-{parsed.Script}");

        if (parsed.Code is "zh" or "yue")
        {
            var zhBase = Languages.Base(tag);
            candidates.Insert(0, zhBase);
        }
        else if (parsed.Code == "no")
        {
            candidates.Insert(0, "nb");
        }
        else if (parsed.Code == "pt" && parsed.Region is null)
        {
            candidates.Add("pt-BR");
        }

        foreach (var candidate in candidates)
        {
            var found = All.FirstOrDefault(c => c.Tag.Equals(candidate, StringComparison.OrdinalIgnoreCase));
            if (found is not null) return found.Tag;
        }
        return null;
    }
}

/// <summary>Languages by their BCP 47 tag.</summary>
public static class Languages
{
    public static IReadOnlyList<string> DeviceLanguages =>
        [CultureInfo.CurrentUICulture.Name is { Length: > 0 } name ? name : "en"];

    // Strictly Simplified-only vs strictly Traditional-only high-frequency characters for zh-Hans / zh-Hant disambiguation.
    // Never include shared characters (such as 知道, 您, 那, 可以, 工作, 地方, 朋友, 家人) in either set.
    private const string HansOnlyChars =
        "这为国个来时们说到会发经对学关现开样动进与还头实机么让点从长将当无问体气电书东车马风见贝门鱼鸟龙" +
        "简体语说请谢欢哪谁么怎么为因虽经还没有应该须觉得喜欢认识时间问题" +
        "东西电脑手机网络软件程序语言翻译解释确认选择设置连接设备键盘鼠标窗口页面链接地址账户错误提示帮" +
        "开始结束继续停止取消保存删除修改添加创建打开关闭发送接收下载上传更新检查安装卸载启动运行登录退出切换调整显示隐" +
        "里面积馆阅读写听讲谈论议证护变响买卖飞鸟鱼龙云风电车马门见贝页";

    private const string HantOnlyChars =
        "這為國個來時們說到會發經對學關現開樣動進與還頭實機麼讓點從長將當無問體氣電書東車馬風見貝門魚鳥龍" +
        "繁體語說請謝歡這哪誰什麼怎麼為什麼因為雖然已經還是沒有應該覺得喜歡認識時間問題" +
        "東西電腦手機網路軟體程式語言翻譯解釋確認選擇設定連接設備鍵盤滑鼠視窗頁面連結地址帳戶錯誤提示幫" +
        "開始結束繼續停止取消儲存刪除修改新增建立開啟關閉傳送接收下載上傳更新檢查安裝解除啟動執行登入登出切換調整顯示隱藏" +
        "裏裡麵館點閱覽寫讀聽講談論議證護讓變響買賣飛鳥魚龍雲風電車馬門見貝頁";

    private static readonly HashSet<char> HansOnly = BuildExclusiveSet(HansOnlyChars, HantOnlyChars);
    private static readonly HashSet<char> HantOnly = BuildExclusiveSet(HantOnlyChars, HansOnlyChars);

    private static HashSet<char> BuildExclusiveSet(string primary, string other)
    {
        var otherSet = new HashSet<char>(other);
        var result = new HashSet<char>();
        foreach (var ch in primary)
        {
            if (!otherSet.Contains(ch)) result.Add(ch);
        }
        return result;
    }

    private static readonly Dictionary<string, string> KnownLanguageNames = new(StringComparer.OrdinalIgnoreCase)
    {
        ["ar"] = "Arabic",
        ["bg"] = "Bulgarian",
        ["ca"] = "Catalan",
        ["cs"] = "Czech",
        ["da"] = "Danish",
        ["de"] = "German",
        ["el"] = "Greek",
        ["en"] = "English",
        ["es"] = "Spanish",
        ["fi"] = "Finnish",
        ["fr"] = "French",
        ["he"] = "Hebrew",
        ["iw"] = "Hebrew",
        ["hi"] = "Hindi",
        ["hr"] = "Croatian",
        ["hu"] = "Hungarian",
        ["id"] = "Indonesian",
        ["it"] = "Italian",
        ["ja"] = "Japanese",
        ["ko"] = "Korean",
        ["ms"] = "Malay",
        ["nb"] = "Norwegian Bokmål",
        ["no"] = "Norwegian",
        ["nl"] = "Dutch",
        ["pl"] = "Polish",
        ["pt"] = "Portuguese",
        ["ro"] = "Romanian",
        ["ru"] = "Russian",
        ["sk"] = "Slovak",
        ["sv"] = "Swedish",
        ["th"] = "Thai",
        ["tr"] = "Turkish",
        ["uk"] = "Ukrainian",
        ["vi"] = "Vietnamese",
        ["zh"] = "Chinese",
        ["yue"] = "Cantonese"
    };

    private static readonly Dictionary<string, string> KnownRegionNames = new(StringComparer.OrdinalIgnoreCase)
    {
        ["BR"] = "Brazil",
        ["PT"] = "Portugal",
        ["US"] = "United States",
        ["GB"] = "United Kingdom",
        ["CA"] = "Canada",
        ["AU"] = "Australia",
        ["IN"] = "India",
        ["CN"] = "China",
        ["TW"] = "Taiwan",
        ["HK"] = "Hong Kong",
        ["MO"] = "Macao",
        ["SG"] = "Singapore",
        ["DE"] = "Germany",
        ["AT"] = "Austria",
        ["CH"] = "Switzerland",
        ["FR"] = "France",
        ["ES"] = "Spain",
        ["MX"] = "Mexico",
        ["JP"] = "Japan",
        ["KR"] = "South Korea"
    };

    // High-signal stopwords for Latin-script language identification.
    private static readonly (string Tag, string[] Words, string[] DistinctiveChars)[] LatinProfiles =
    [
        ("en", ["the", "and", "is", "to", "of", "in", "that", "it", "for", "you", "with", "on", "are", "this", "have", "be", "not", "was", "were", "but", "can", "from", "will", "your", "they", "would", "there", "their", "what", "about", "when", "please", "thanks", "hello", "tomorrow", "yesterday", "i", "we", "he", "she", "my", "our", "has", "had", "do", "does", "did", "am", "good", "very", "just", "here", "been", "could", "should", "don't", "can't", "it's", "i'm", "we're"], []),
        ("de", ["der", "die", "das", "und", "ist", "ich", "nicht", "sie", "ein", "eine", "mit", "auf", "für", "haben", "werden", "auch", "noch", "aber", "wie", "wir", "bitte", "danke", "hallo", "morgen", "gestern", "kann", "war", "zum", "zur", "bei", "von", "aus", "dem", "den", "des", "habe", "sind", "schon", "sehr"], ["ä", "ö", "ü", "ß"]),
        ("fr", ["le", "la", "les", "de", "des", "du", "un", "une", "et", "est", "que", "qui", "dans", "pour", "pas", "vous", "nous", "avec", "sur", "sont", "mais", "cette", "tout", "bien", "merci", "bonjour", "demain", "hier", "peux", "suis", "fait", "aussi", "très", "être", "avoir", "c'est", "n'est", "j'ai"], ["é", "è", "ê", "ë", "ç", "à", "ù", "ô", "î", "œ"]),
        ("es", ["el", "la", "los", "las", "de", "del", "en", "que", "y", "es", "por", "para", "con", "una", "uno", "no", "se", "su", "pero", "más", "como", "está", "son", "muy", "gracias", "hola", "mañana", "ayer", "puedes", "puedo", "tengo", "también", "todo", "sobre", "cuando", "hola", "estaba"], ["ñ", "¿", "¡", "á", "é", "í", "ó", "ú"]),
        ("pt", ["o", "a", "os", "as", "de", "do", "da", "dos", "das", "em", "no", "na", "que", "e", "é", "para", "com", "um", "uma", "não", "por", "mais", "como", "mas", "foi", "você", "obrigado", "obrigada", "olá", "amanhã", "ontem", "pode", "estava", "muito", "também", "isso", "aqui"], ["ã", "õ", "ç", "ê", "á", "é", "í", "ó", "ú"]),
        ("it", ["il", "lo", "la", "i", "gli", "le", "di", "del", "della", "che", "e", "è", "per", "con", "non", "una", "uno", "sono", "come", "anche", "questo", "questa", "grazie", "ciao", "domani", "ieri", "puoi", "posso", "molto", "tutto", "perché", "quando", "così", "ma", "nel", "nella"], ["à", "è", "é", "ì", "ò", "ù"]),
        ("nl", ["de", "het", "een", "en", "van", "in", "is", "op", "te", "dat", "die", "voor", "met", "niet", "zijn", "aan", "ook", "maar", "om", "als", "bij", "nog", "wel", "kan", "heeft", "naar", "dan", "zo", "ik", "je", "wij", "bedankt", "morgen", "gisteren", "goed"], ["ij"]),
        ("pl", ["nie", "się", "jest", "że", "to", "na", "do", "w", "z", "i", "za", "po", "od", "jak", "ale", "czy", "już", "tylko", "bardzo", "dziękuję", "cześć", "jutro", "wczoraj", "możesz", "jestem", "przez", "dla", "tym", "tego"], ["ł", "ą", "ę", "ś", "ć", "ź", "ż", "ń", "ó"]),
        ("sv", ["och", "att", "det", "som", "en", "ett", "på", "är", "för", "med", "till", "inte", "av", "om", "har", "jag", "vi", "kan", "från", "men", "så", "tack", "hej", "imorgon", "igår", "också", "eller", "vara"], ["å", "ä", "ö"]),
        ("da", ["og", "at", "det", "som", "en", "et", "på", "er", "for", "med", "til", "ikke", "af", "om", "har", "jeg", "vi", "kan", "fra", "men", "så", "tak", "hej", "morgen", "går", "også", "eller", "være"], ["æ", "ø", "å"]),
        ("nb", ["og", "å", "det", "som", "en", "et", "på", "er", "for", "med", "til", "ikke", "av", "om", "har", "jeg", "vi", "kan", "fra", "men", "så", "takk", "hei", "morgen", "går", "også", "eller", "være"], ["æ", "ø", "å"]),
        ("fi", ["ja", "on", "ei", "että", "se", "kun", "oli", "ole", "hän", "mutta", "niin", "vain", "myös", "tai", "jos", "kiitos", "hei", "huomenna", "eilen", "voi", "olla", "kaikki", "tämä"], ["ä", "ö"]),
        ("cs", ["je", "se", "na", "v", "a", "to", "že", "do", "pro", "ale", "jsem", "jsou", "byl", "jako", "tak", "děkuji", "ahoj", "zítra", "včera", "můžeš", "který", "není"], ["ř", "ě", "ů", "č", "š", "ž", "ý", "á", "í", "é"]),
        ("sk", ["je", "sa", "na", "v", "a", "to", "že", "do", "pre", "ale", "som", "sú", "bol", "ako", "tak", "ďakujem", "ahoj", "zajtra", "včera", "môžeš", "ktorý", "nie"], ["ľ", "ĺ", "ŕ", "ô", "ä", "č", "š", "ž", "ď", "ť", "ň"]),
        ("hr", ["je", "i", "u", "na", "se", "da", "za", "su", "od", "ali", "nije", "kao", "što", "hvala", "bok", "sutra", "jučer", "možeš", "sam", "biti", "ovo"], ["č", "ć", "đ", "š", "ž"]),
        ("hu", ["a", "az", "és", "hogy", "nem", "is", "egy", "van", "de", "volt", "meg", "már", "csak", "vagy", "köszönöm", "szia", "holnap", "tegnap", "lehet", "nagyon", "minden"], ["ő", "ű", "á", "é", "í", "ó", "ö", "ú", "ü"]),
        ("ro", ["și", "în", "de", "la", "cu", "pe", "nu", "este", "pentru", "care", "din", "să", "dar", "mai", "mulțumesc", "salut", "mâine", "ieri", "poți", "fost", "foarte"], ["ă", "â", "î", "ș", "ț", "ş", "ţ"]),
        ("tr", ["ve", "bir", "bu", "için", "ile", "da", "de", "mi", "ama", "çok", "daha", "olarak", "gibi", "var", "yok", "teşekkürler", "merhaba", "yarın", "dün", "olan", "kadar"], ["ğ", "ı", "İ", "ş", "ç", "ö", "ü"]),
        ("vi", ["và", "của", "là", "có", "trong", "cho", "không", "được", "này", "với", "những", "một", "người", "tôi", "bạn", "cảm", "ơn", "chào", "ngày", "mai", "hôm", "qua"], ["ă", "â", "đ", "ê", "ô", "ơ", "ư", "ạ", "ả", "ấ", "ầ", "ể", "ệ", "ị", "ọ", "ộ", "ớ", "ợ", "ụ", "ứ", "ự"]),
        ("id", ["dan", "yang", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "tidak", "ada", "pada", "juga", "saya", "anda", "terima", "kasih", "halo", "besok", "kemarin", "bisa", "sudah", "akan"], []),
        ("ms", ["dan", "yang", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "tidak", "ada", "pada", "juga", "saya", "awak", "terima", "kasih", "esok", "semalam", "boleh", "sudah", "akan", "tetapi"], []),
        ("ca", ["el", "la", "els", "les", "de", "del", "en", "que", "i", "és", "per", "amb", "una", "un", "no", "es", "però", "més", "com", "està", "són", "molt", "gràcies", "hola", "demà", "ahir", "pots"], ["ç", "à", "è", "é", "í", "ò", "ó", "ú", "ï", "ü", "l·l"])
    ];

    /// <summary>The language of <paramref name="text"/>, or null when it is too short to tell.</summary>
    public static string? Detect(string text, IReadOnlyList<string>? device = null)
    {
        var dev = device ?? DeviceLanguages;
        var east = 0;
        var kana = 0;
        var words = 0;
        var isInWord = false;
        var letters = 0;

        foreach (var rune in text.EnumerateRunes())
        {
            var isEast = Script.IsEastAsian(rune);
            var isLetter = Rune.IsLetter(rune);
            if (isLetter) letters++;
            var isOtherLetter = isLetter && !isEast;
            if (isEast) east++;
            if (Script.IsKana(rune)) kana++;
            if (isOtherLetter && !isInWord) words++;
            isInWord = isOtherLetter || (isInWord && rune.Value == '\'');
        }

        if (east + words == 0) return null;

        // One Chinese character says about as much as one English word.
        if (east > 0 && east >= words)
        {
            if (kana * 10 >= east) return "ja";

            var hansScore = 0;
            var hantScore = 0;
            foreach (var ch in text)
            {
                if (HansOnly.Contains(ch)) hansScore++;
                if (HantOnly.Contains(ch)) hantScore++;
            }
            if (hansScore == 0 && hantScore == 0)
            {
                var devZh = dev.Select(Base).FirstOrDefault(b => b.StartsWith("zh", StringComparison.Ordinal));
                return devZh ?? "zh-Hans";
            }
            return hantScore > hansScore ? "zh-Hant" : "zh-Hans";
        }

        var isShort = letters < 40;
        if (RecognizeNonEast(text, hints: null) is { } best && best.Sure > (isShort ? 0.7 : 0.4))
            return best.Tag;

        if (!isShort) return null;

        var hints = new HashSet<string>(dev.Select(Base), StringComparer.Ordinal);
        if (hints.Count > 0 && RecognizeNonEast(text, hints) is { } hinted && hinted.Sure > 0.6)
            return hinted.Tag;

        return null;
    }

    private static (string Tag, double Sure)? RecognizeNonEast(string text, HashSet<string>? hints)
    {
        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        var totalLetters = 0;
        foreach (var rune in text.EnumerateRunes())
        {
            if (Script.Family(rune) is { } family)
            {
                counts[family] = counts.GetValueOrDefault(family) + 1;
                totalLetters++;
            }
        }
        if (totalLetters == 0) return null;

        // Non-Latin scripts are uniquely identifiable by Unicode block.
        var topFamily = counts.OrderByDescending(kv => kv.Value).First();
        var ratio = (double)topFamily.Value / totalLetters;

        switch (topFamily.Key)
        {
            case "hangul": return ("ko", ratio);
            case "greek": return ("el", ratio);
            case "hebrew": return ("he", ratio);
            case "arabic": return ("ar", ratio);
            case "indic": return ("hi", ratio);
            case "southeast": return ("th", ratio);
            case "cyrillic":
            {
                var lower = text.ToLowerInvariant();
                if (lower.IndexOfAny(['ї', 'є', 'і', 'ґ']) >= 0) return ("uk", 0.95);
                if (lower.Contains('ъ') && !lower.Contains('ы') && !lower.Contains('ё') && !lower.Contains('э'))
                    return ("bg", 0.85);
                return ("ru", ratio * 0.9);
            }
            case "latin":
                return RecognizeLatin(text, hints);
            default:
                return null;
        }
    }

    private static (string Tag, double Sure)? RecognizeLatin(string text, HashSet<string>? hints)
    {
        var lower = text.ToLowerInvariant();
        var wordList = ExtractLatinWords(lower);
        if (wordList.Count == 0) return null;

        // Count how many profiles contain each stopword so language-exclusive words weigh more than cross-language ones.
        var scores = new Dictionary<string, double>(StringComparer.Ordinal);
        foreach (var (tag, stopWords, distinctive) in LatinProfiles)
        {
            var stopSet = new HashSet<string>(stopWords, StringComparer.Ordinal);
            double score = 0;
            foreach (var w in wordList)
            {
                if (stopSet.Contains(w))
                {
                    var sharedCount = LatinWordLangCount.GetValueOrDefault(w, 1);
                    score += sharedCount == 1 ? 3.0 : 2.0 / Math.Sqrt(sharedCount);
                }
            }
            foreach (var marker in distinctive)
            {
                if (lower.Contains(marker, StringComparison.Ordinal))
                    score += marker.Length > 1 ? 1.5 : 1.0;
            }
            if (hints is not null && hints.Contains(tag) && score > 0)
                score *= 1.35;
            if (score > 0)
                scores[tag] = score;
        }

        if (scores.Count == 0)
        {
            // If hints exist and text is pure ASCII Latin, gently prefer device Latin language.
            if (hints is not null)
            {
                foreach (var (tag, _, _) in LatinProfiles)
                {
                    if (hints.Contains(tag)) return (tag, 0.65);
                }
            }
            return null;
        }

        var ordered = scores.OrderByDescending(kv => kv.Value).ToList();
        var first = ordered[0];
        var second = ordered.Count > 1 ? ordered[1].Value : 0.0;
        // Confidence reflects clear lead over the runner-up (independent of how many unrelated languages matched 1 shared short word).
        var margin = first.Value / (first.Value + second + 0.5);
        var boost = first.Value >= 5.0 ? 0.14 : (first.Value >= 3.0 ? 0.08 : 0.0);
        var confidence = Math.Min(0.99, margin + boost);
        return (first.Key, confidence);
    }

    private static readonly Dictionary<string, int> LatinWordLangCount = BuildLatinWordLangCount();

    private static Dictionary<string, int> BuildLatinWordLangCount()
    {
        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var (_, words, _) in LatinProfiles)
        {
            foreach (var w in words.Distinct(StringComparer.Ordinal))
                counts[w] = counts.GetValueOrDefault(w) + 1;
        }
        return counts;
    }

    private static List<string> ExtractLatinWords(string lower)
    {
        var words = new List<string>();
        var start = -1;
        for (var i = 0; i < lower.Length; i++)
        {
            var c = lower[i];
            var isWordChar = char.IsLetter(c) || (c is '\'' or '’' && start >= 0 && i + 1 < lower.Length && char.IsLetter(lower[i + 1]));
            if (isWordChar)
            {
                if (start < 0) start = i;
            }
            else if (start >= 0)
            {
                words.Add(lower[start..i].Replace('’', '\''));
                start = -1;
            }
        }
        if (start >= 0) words.Add(lower[start..].Replace('’', '\''));
        return words;
    }

    /// <summary>Chinese or Japanese text with words of another language between it, as people write at work.</summary>
    public static bool IsMixed(string text)
    {
        var hasEast = false;
        foreach (var rune in text.EnumerateRunes())
        {
            if (Script.IsEastAsian(rune)) { hasEast = true; break; }
        }
        if (!hasEast) return false;

        var words = 0;
        var isInWord = false;
        foreach (var rune in text.EnumerateRunes())
        {
            var isLatin = Script.Family(rune) == "latin";
            if (isLatin && !isInWord) words++;
            isInWord = isLatin;
        }
        return words >= 2;
    }

    /// <summary>The name in English, for a prompt: "Chinese (Simplified)", "Portuguese (Brazil)".</summary>
    public static string EnglishName(string tag)
    {
        var parsed = ParseTag(tag);
        if (parsed.Code is null) return tag;

        if (parsed.Code is "zh" or "yue")
        {
            var script = parsed.Script ?? InferChineseScript(parsed.Region);
            return script == "Hant" ? "Chinese (Traditional)" : "Chinese (Simplified)";
        }

        if (!KnownLanguageNames.TryGetValue(parsed.Code, out var name))
        {
            try
            {
                name = CultureInfo.GetCultureInfo(parsed.Code).EnglishName;
            }
            catch
            {
                return tag;
            }
        }

        if (parsed.Region is not null)
        {
            if (KnownRegionNames.TryGetValue(parsed.Region, out var place))
                return $"{name} ({place})";
            try
            {
                var region = new RegionInfo(parsed.Region);
                return $"{name} ({region.EnglishName})";
            }
            catch
            {
                return name;
            }
        }
        return name;
    }

    /// <summary>Where Translate goes with <paramref name="text"/>: the picked language, or the way back when the text is in it already.</summary>
    public static string Target(
        string text,
        string? from = null,
        WritingSettings? settings = null,
        IReadOnlyList<string>? device = null,
        bool? turnsBack = null)
    {
        settings ??= new WritingSettings();
        var dev = device ?? DeviceLanguages;
        var to = First(settings, dev);
        if (!(turnsBack ?? settings.TurnsTranslationsBack) || !IsInFirst(text, from, settings, dev))
            return to;
        if (settings.TranslateBack is { } back && !IsSame(back, to)) return back;
        if (dev.FirstOrDefault(d => !IsSame(d, to)) is { } other) return other;
        return IsSame(to, "en") ? "es" : "en";
    }

    /// <summary>The text goes the way back.</summary>
    public static bool IsInFirst(
        string text,
        string? from = null,
        WritingSettings? settings = null,
        IReadOnlyList<string>? device = null)
    {
        settings ??= new WritingSettings();
        var dev = device ?? DeviceLanguages;
        var detected = from ?? Detect(text, dev);
        return detected is not null && IsSame(detected, First(settings, dev));
    }

    /// <summary>Saves the language that the person picked in Translate for a text.</summary>
    public static WritingSettings Save(
        string tag,
        bool isBack,
        WritingSettings settings,
        IReadOnlyList<string>? device = null)
    {
        var dev = device ?? DeviceLanguages;
        if (!isBack) return settings with { TranslateTo = tag };
        if (!IsSame(tag, First(settings, dev))) return settings with { TranslateBack = tag };
        return settings;
    }

    private static string First(WritingSettings settings, IReadOnlyList<string> device) =>
        settings.TranslateTo ?? (device.Count > 0 ? device[0] : "en");

    /// <summary>American and British English are one language here. Simplified and Traditional Chinese are two.</summary>
    public static bool IsSame(string one, string other) => Base(one) == Base(other);

    /// <summary>No region, and a script for Chinese only.</summary>
    public static string Base(string tag)
    {
        var parsed = ParseTag(tag);
        if (parsed.Code is null) return tag;
        if (parsed.Code is "zh" or "yue")
        {
            var script = parsed.Script ?? InferChineseScript(parsed.Region);
            return script == "Hant" ? "zh-Hant" : "zh-Hans";
        }
        return parsed.Code == "no" ? "nb" : parsed.Code;
    }

    public static string? Known(string tag) => LanguageChoices.Known(tag);

    internal static (string? Code, string? Script, string? Region) ParseTag(string tag)
    {
        if (string.IsNullOrWhiteSpace(tag)) return (null, null, null);
        var parts = tag.Replace('_', '-').Split('-', StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length == 0) return (null, null, null);

        var code = parts[0].ToLowerInvariant();
        string? script = null;
        string? region = null;
        for (var i = 1; i < parts.Length; i++)
        {
            var part = parts[i];
            if (part.Length == 4 && part.All(char.IsAsciiLetter))
            {
                script = char.ToUpperInvariant(part[0]) + part[1..].ToLowerInvariant();
            }
            else if ((part.Length == 2 && part.All(char.IsAsciiLetter)) || (part.Length == 3 && part.All(char.IsAsciiDigit)))
            {
                region = part.ToUpperInvariant();
            }
        }
        return (code, script, region);
    }

    private static string InferChineseScript(string? region) =>
        region is "TW" or "HK" or "MO" ? "Hant" : "Hans";
}
