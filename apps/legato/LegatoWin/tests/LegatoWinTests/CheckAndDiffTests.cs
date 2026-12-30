using System.Runtime.CompilerServices;
using System.Text;
using LegatoCore.Check;
using LegatoCore.Model;
using LegatoCore.Prompts;
using LegatoCore.Providers;
using LegatoCore.Rewrite;
using LegatoCore.Text;
using Xunit;

namespace LegatoWinTests;

public sealed class CheckAndDiffTests
{
    // -----------------------------------------------------------------------
    // Sentence.Split
    // -----------------------------------------------------------------------

    [Theory]
    [InlineData("One. Two! Three?", new[] { "One.", "Two!", "Three?" })]
    [InlineData("See Dr. Reyes at 3 today. Thanks", new[] { "See Dr. Reyes at 3 today.", "Thanks" })]
    [InlineData("Read https://example.com/a.b?c=d. Then call.", new[] { "Read https://example.com/a.b?c=d.", "Then call." })]
    [InlineData("你好。明天见！", new[] { "你好。", "明天见！" })]
    [InlineData("Dear Ana,\n\nThanks.", new[] { "Dear Ana,", "Thanks." })]
    [InlineData("Wir treffen uns am 3. Mai. Bis dann!", new[] { "Wir treffen uns am 3. Mai.", "Bis dann!" })]
    [InlineData("My flight to St. Louis leave at nine.", new[] { "My flight to St. Louis leave at nine." })]
    [InlineData("J. K. Rowling met Sen. Warren. He works at Acme Ltd. in Kent.",
        new[] { "J. K. Rowling met Sen. Warren.", "He works at Acme Ltd. in Kent." })]
    [InlineData("He came 1st. She came last.", new[] { "He came 1st.", "She came last." })]
    [InlineData("See Fig. 2 and Art. 5 of it. I said no. Then I left.",
        new[] { "See Fig. 2 and Art. 5 of it.", "I said no.", "Then I left." })]
    [InlineData("今日は良い天気ですね。散歩に行きましょう！「はい。」と言った。",
        new[] { "今日は良い天気ですね。", "散歩に行きましょう！", "「はい。」", "と言った。" })]
    [InlineData("老师说：“你们要认真学习。”“好的！”我们一起回答。",
        new[] { "老师说：“你们要认真学习。”", "“好的！”", "我们一起回答。" })]
    [InlineData("\"Did you eat?\" my brother asked. \"Not yet.\" He sat down.",
        new[] { "\"Did you eat?\" my brother asked.", "\"Not yet.\"", "He sat down." })]
    [InlineData("„Kommst du heute?“ fragte sie. Ich blieb.",
        new[] { "„Kommst du heute?“ fragte sie.", "Ich blieb." })]
    [InlineData(" \n\n ", new string[0])]
    [InlineData("", new string[0])]
    public void SentenceSplitHandlesAbbreviationsNumbersUrlsCjkAndQuotes(string text, string[] expected)
    {
        Assert.Equal(expected, Sentence.Split(text).Select(s => s.Text).ToArray());
    }

    [Fact]
    public void SentenceRangeIsExactInUtf16AndListMarksAreSeparated()
    {
        var text = "👋🏽 Hi there!  \r\n\r\n- Tea 🍵 please.\n2. 你好。 ok";
        var sentences = Sentence.Split(text);
        foreach (var s in sentences)
        {
            Assert.Equal(s.Text, s.Range.SubstringOf(text));
        }
        Assert.Contains("- ", sentences.Select(s => s.Mark));

        var list = Sentence.Split("- two apples\n1. Mix it. Then rest.\na) cut");
        Assert.Equal(["two apples", "Mix it.", "Then rest.", "cut"], list.Select(s => s.Text));
        Assert.Equal(["- ", "1. ", "", "a) "], list.Select(s => s.Mark));
        Assert.Equal([true, true, false, true], list.Select(s => s.StartsLine));
        Assert.Equal([false, false, false, true], list.Select(s => s.IsLast));
    }

    [Fact]
    public void SentenceIsOpenDetectsUnfinishedSentences()
    {
        Assert.True(Sentence.Split("I was wondering if").Last().IsOpen);
        Assert.False(Sentence.Split("He said \"go.\"").Last().IsOpen);
        Assert.Equal([false, true], Sentence.Split("Go home. Then").Select(s => s.IsLast));
    }

    // -----------------------------------------------------------------------
    // WordDiff
    // -----------------------------------------------------------------------

    [Fact]
    public void WordDiffMergesTouchingChangesNeverSplitsEnglishWordsAndComparesCjkByChar()
    {
        static string[] Edits(string oldText, string newText) =>
            new WordDiff(oldText, newText).Edits.Select(e => $"{e.Original}>{e.Replacement}").ToArray();

        Assert.Equal(["have went>went"], Edits("I have went to the store.", "I went to the store."));
        Assert.Equal(["tomorow>tomorrow"], Edits("See you tomorow.", "See you tomorrow."));
        Assert.Equal(["的>得"], Edits("他跑的很快。", "他跑得很快。"));
    }

    [Theory]
    [InlineData("He dont know where the keys is", "He doesn't know where the keys are")]
    [InlineData("👋 its a nice day,isnt it", "👋 It's a nice day, isn't it")]
    [InlineData("我们 tomorow 见。", "我们 tomorrow 见。")]
    [InlineData("a b c", "")]
    [InlineData("", "new")]
    [InlineData("The the cat", "The cat")]
    [InlineData("Hello world", "Hello, world!")]
    public void WordDiffEditsAndPiecesReconstructExactNewTextWithOffset(string oldText, string newText)
    {
        const string prefix = "👍 前 ";
        var diff = new WordDiff(oldText, newText, offset: prefix.Length);

        var sb = new StringBuilder(prefix + oldText);
        foreach (var edit in diff.Edits.Reverse())
        {
            Assert.Equal(edit.Original, sb.ToString(edit.Range.Location, edit.Range.Length));
            sb.Remove(edit.Range.Location, edit.Range.Length);
            sb.Insert(edit.Range.Location, edit.Replacement);
        }

        Assert.Equal(prefix + newText, sb.ToString());
        Assert.Equal(newText, string.Concat(diff.Pieces.Where(p => p.Change != DiffChange.Removed).Select(p => p.Text)));
        Assert.Equal(oldText, string.Concat(diff.Pieces.Where(p => p.Change != DiffChange.Added).Select(p => p.Text)));
    }

    [Fact]
    public void WordDiffAcceptedAndLikenessAndDiffPieceChangesWork()
    {
        // Accepted refuses steps selectively
        var accepted = WordDiff.Accepted(
            "Ask Flowt, they answers fast.",
            "Ask Flow, they answer fast.",
            step => step.Removed.Contains("Flowt", StringComparison.Ordinal));
        Assert.Equal("Ask Flowt, they answer fast.", accepted);

        // Plain normalizes typography so curly quotes stay unchanged when refused
        var plainKept = WordDiff.Accepted(
            "“Yes”, he say.",
            "\"Yes\", he says.",
            step => WordDiff.Plain(step.Removed) == WordDiff.Plain(step.Added));
        Assert.Equal("“Yes”, he says.", plainKept);

        // Likeness & DiffPiece.Changes thresholds
        Assert.Equal(1.0, WordDiff.Likeness("Same text.", "Same text."));
        Assert.True(WordDiff.Likeness("We meet on Monday at ten.", "We meet Monday at ten.") > 0.7);
        Assert.Empty(DiffPiece.Changes("We meet on Monday at ten.", "Quite another thing, really"));
        Assert.NotEmpty(DiffPiece.Changes("We meet on Monday at ten.", "We meet Monday at ten."));

        var harbor = string.Concat(Enumerable.Repeat("The harbor lies north of the old town and every boat waits there until the wind turns. ", 14));
        var bakery = string.Concat(Enumerable.Repeat("Our bakery opens at seven on Linden Street, so people stand in line for fresh rolls. ", 14));
        Assert.Empty(DiffPiece.Changes(harbor, bakery));
        Assert.NotEmpty(DiffPiece.Changes(harbor, harbor + "Our bakery opens at seven."));

        var longText = string.Concat(Enumerable.Repeat("word ", 2000));
        Assert.Empty(DiffPiece.Changes(longText, longText + "more"));
    }

    // -----------------------------------------------------------------------
    // Guards.Corrected
    // -----------------------------------------------------------------------

    private static string? Guarded(
        string text,
        string answer,
        string[]? keep = null,
        bool hasOwnRules = false,
        CorrectionKind kind = CorrectionKind.Mistake)
    {
        var sentence = Sentence.Split(text).Last();
        return new Guards(keep, hasOwnRules).Corrected(sentence, answer, kind);
    }

    [Fact]
    public void GuardsBasicPassIdenticalNewlineAndListMark()
    {
        Assert.Equal("He goes home.", Guarded("He go home.", "He goes home."));
        Assert.Null(Guarded("He goes home.", " He goes home. "));
        Assert.Null(Guarded("He go home.", "He goes\nhome."));
        Assert.Null(Guarded("He go home.", "He goes\r\nhome."));
        Assert.Equal("He goes.", Guarded("He go.", "\"He goes.\""));
        Assert.Equal("two sleeping bags", Guarded("- two sleeping bag", "- two sleeping bags"));
    }

    [Fact]
    public void GuardsUnfinishedSentenceAndDigitsAndKeepWords()
    {
        Assert.Null(Guarded("I was wondering if", "I was wondering if."));
        Assert.Equal("I received it but the", Guarded("I recieved it but the", "I received it but the."));

        // Digits cannot change without own rules
        Assert.Null(Guarded("We need 3 rooms at 14:30.", "We need three rooms at 14:30."));
        Assert.Null(Guarded("It cost 1,200 euro.", "It costs 1,300 euros."));

        // Own rules allow turning a digit into a word, but not inventing a new digit
        Assert.Equal("We need three rooms.", Guarded("We need 3 rooms.", "We need three rooms.", hasOwnRules: true));
        Assert.Null(Guarded("We need 3 rooms.", "We need 4 rooms.", hasOwnRules: true));

        // Keep words preserved while rest of sentence is fixed
        Assert.Equal(
            "Ask Flowt, they answer fast.",
            Guarded("Ask Flowt, they answers fast.", "Ask Flow, they answer fast.", keep: ["Flowt"]));
    }

    [Theory]
    [InlineData("Look at https://example.com/setup, it work.", "Look at the page, it works.", "Look at https://example.com/setup, it works.")]
    [InlineData("Look at docs/instalation.md, the step dont work.", "Look at docs/installation.md, the step doesn't work.", "Look at docs/instalation.md, the step doesn't work.")]
    [InlineData("Run `npm instal` first, then the page load fine.", "Run `npm install` first, then the page loads fine.", "Run `npm instal` first, then the page loads fine.")]
    [InlineData("My email is ana.recieve@example.com, please writes me.", "My email is ana.receive@example.com, please write me.", "My email is ana.recieve@example.com, please write me.")]
    public void GuardsProtectLinksPathsCodeAndEmails(string text, string answer, string expected)
    {
        Assert.Equal(expected, Guarded(text, answer));
    }

    [Theory]
    [InlineData("can you tell me where is the bathroom", "can you tell me where the bathroom is", "can you tell me where the bathroom is")]
    [InlineData("I dont know what time is it", "I don't know what time it is", "I don't know what time it is")]
    [InlineData("Ich habe gesehen ihn gestern", "Ich habe ihn gestern gesehen", "Ich habe ihn gestern gesehen")]
    [InlineData("I explained him the problem", "I explained the problem to him", "I explained the problem to him")]
    [InlineData("とても楽しいでした", "とても楽しかったです", "とても楽しかったです")]
    [InlineData("Tomorrow go we to school", "We go to school tomorrow", "We go to school tomorrow")]
    [InlineData("I went to the the store and", "I went to the store and then", "I went to the store and")]
    [InlineData("I recieved it but the", "I received it but the package was late", "I received it but the")]
    [InlineData("I was wondering if", "I was wondering if you can help me", null)]
    [InlineData("Ich weiß nicht wo er hat gewesen", "Ich weiß nicht, wo er gewesen ist", null)]
    public void GuardsOpenSentenceAllowsMovedWordsButDropsHallucinatedTail(string text, string answer, string? expected)
    {
        Assert.Equal(expected, Guarded(text, answer));
    }

    [Theory]
    [InlineData("donde esta la fiesta", "¿Dónde está la fiesta?", "Dónde está la fiesta")]
    [InlineData("hola ana, donde esta la fiesta", "Hola Ana, ¿dónde está la fiesta?", "Hola Ana, dónde está la fiesta")]
    [InlineData("que bonito dia", "¡Qué bonito día!", "Qué bonito día")]
    [InlineData("¿donde esta la fiesta", "¿Dónde está la fiesta?", "¿Dónde está la fiesta")]
    [InlineData("¿donde esta la fiesta?", "¿Dónde está la fiesta?", "¿Dónde está la fiesta?")]
    public void GuardsSpanishInvertedMarksComeInPairs(string text, string answer, string expected)
    {
        Assert.Equal(expected, Guarded(text, answer));
    }

    [Theory]
    [InlineData("“Their is no time”, he said.", "\"There is no time\", he said.", "“There is no time”, he said.")]
    [InlineData("He said “lets go too the park”.", "He said \"let's go to the park\".", "He said “let's go to the park”.")]
    [InlineData("I read the book “Harry Poter” yesterday.", "I read the book \"Harry Potter\" yesterday.", "I read the book “Harry Potter” yesterday.")]
    [InlineData("Er sagt „ich komme morgen“ und geht nach hause.", "Er sagt \"Ich komme morgen\" und geht nach Hause.", "Er sagt „Ich komme morgen“ und geht nach Hause.")]
    [InlineData("wait – i forgot it.", "wait - I forgot it.", "wait – I forgot it.")]
    [InlineData("wait… i forgot it.", "wait... I forgot it.", "wait… I forgot it.")]
    [InlineData("wait... i forgot it.", "wait… I forgot it.", "wait... I forgot it.")]
    [InlineData("It’s here but they was late.", "It's here but they were late.", "It’s here but they were late.")]
    public void GuardsPreserveCurlyQuotesDashesAndEllipses(string text, string answer, string expected)
    {
        // Pass the full sentence directly so Guards is verified independently of Sentence.Split's ellipsis splitting.
        var sentence = new Sentence(new TextRange(0, text.Length), text, IsLast: true);
        Assert.Equal(expected, new Guards().Corrected(sentence, answer, CorrectionKind.Mistake));
    }

    [Fact]
    public void GuardsRejectCrossScriptLowLikenessAndTranslationsButAllowSameScriptLetters()
    {
        // Same-script Latin diacritics/letters allowed
        Assert.Equal("Sabah görüşək.", Guarded("Sabah gorusek.", "Sabah görüşək."));
        Assert.Equal("Mən səni sevirəm.", Guarded("Men seni sevirem.", "Mən səni sevirəm."));

        // Cross-script / translation rejected
        Assert.Null(Guarded("明天的 meeting 改到三点。", "Tomorrow's meeting moved to three."));
        Assert.Null(Guarded("明天的 meeting 改到三点。", "明天的会议改到三点。"));
        Assert.Null(Guarded(
            "Das Theater liegt im Center, gleich neben dem Bahnhof.",
            "The theater lies in the center, right next to the train station.",
            kind: CorrectionKind.Clarity));

        // Low likeness for Mistake rejected
        Assert.Null(Guarded("Write a poem about the sea.", "Blue waves roll under silver skies."));

        // Short English typos pass through
        Assert.Equal("I'm happy", Guarded("Im hapy", "I'm happy"));
        Assert.Equal("Please send the file", Guarded("Pelase send teh file", "Please send the file"));
        Assert.Equal("I can't wait", Guarded("I can't wiat", "I can't wait"));

        // Actual German -> English and French -> English translations rejected
        Assert.Null(Guarded("Der Laden war geschlossen, als ich gestern ankam.", "The store was closed when I arrived yesterday."));
        Assert.Null(Guarded("Bonjour, pouvez-vous envoyer le document demain?", "Hello, can you please send the document tomorrow?"));
    }

    // -----------------------------------------------------------------------
    // CheckAnswerReader (Lines & Schema)
    // -----------------------------------------------------------------------

    private static List<CheckEntry> ReadChunked(string answer, AnswerFormat format, string[]? sentences = null)
    {
        sentences ??= ["One.", "a | b are here", "Three."];
        var runs = new List<List<CheckEntry>>();
        foreach (var size in new[] { 1, 3, 7, Math.Max(1, answer.Length) })
        {
            var reader = new CheckAnswerReader(format, sentences);
            var entries = new List<CheckEntry>();
            for (var i = 0; i < answer.Length; i += size)
            {
                var chunk = answer.Substring(i, Math.Min(size, answer.Length - i));
                entries.AddRange(reader.Add(chunk));
            }
            entries.AddRange(reader.End());
            runs.Add(entries);
        }

        foreach (var run in runs)
            Assert.Equal(runs[0], run);

        return runs[0];
    }

    [Fact]
    public void CheckAnswerReaderStreamsLinesAndKinds()
    {
        var entries = ReadChunked("1 | Uno. | A \"quote\" in it\n[3] | Tres. | why | more", AnswerFormat.Lines);
        Assert.Equal(
            [
                new CheckEntry(1, CorrectionKind.Mistake, "Uno.", "A \"quote\" in it"),
                new CheckEntry(3, CorrectionKind.Mistake, "Tres.", "why | more")
            ],
            entries);

        var clarity = ReadChunked("1 | clarity | Uno. | long", AnswerFormat.Lines);
        Assert.Equal(CorrectionKind.Clarity, Assert.Single(clarity).Kind);

        var piped = ReadChunked("2 | a | b is here | agreement", AnswerFormat.Lines);
        var entry = Assert.Single(piped);
        Assert.Equal("a | b is here", entry.Corrected);
        Assert.Equal("agreement", entry.Reason);
    }

    [Theory]
    [InlineData("apples | pears", "apples | pear | agreement", "apples | pear", "agreement")]
    [InlineData("apples | pears", "apples | pear |", "apples | pear", "")]
    [InlineData("apples | pears", "apples, pears", "apples, pears", "")]
    [InlineData("| apples | pears |", "| apples | pear | | agreement", "| apples | pear |", "agreement")]
    [InlineData("Mistake | cost", "Mistake | costs | agreement", "Mistake | costs", "agreement")]
    [InlineData("apples | pears | oranges.", "apples, pears, and oranges. | Replaced separators with commas.", null, "")]
    [InlineData("apples | pears", "apples | pear", null, "")]
    [InlineData("apples | pears", "apples | pear | a sign | is missing", null, "")]
    public void CheckAnswerReaderDisambiguatesPipeCountInSentences(string old, string answer, string? expected, string reason)
    {
        var variants = new[]
        {
            (CorrectionKind.Mistake, ""),
            (CorrectionKind.Mistake, "mistake | "),
            (CorrectionKind.Clarity, "clarity | ")
        };

        foreach (var (kind, mark) in variants)
        {
            if (old.StartsWith("Mistake", StringComparison.Ordinal) && mark.Length > 0) continue;
            var entries = ReadChunked($"1 | {mark}{answer}", AnswerFormat.Lines, [old]);
            if (expected is null)
                Assert.Empty(entries);
            else
                Assert.Equal([new CheckEntry(1, kind, expected, reason)], entries);
        }
    }

    [Theory]
    [InlineData("OK")]
    [InlineData("ok.")]
    [InlineData("```\nOK\n```")]
    public void CheckAnswerReaderAcceptsOkVariants(string answer)
    {
        Assert.Empty(ReadChunked(answer, AnswerFormat.Lines));
    }

    [Theory]
    [InlineData("9 | Nine. | no such sentence")]
    [InlineData("0 | Zero. | no")]
    [InlineData("Here is a poem about the sea.")]
    [InlineData("OK\nHere is a poem.")]
    [InlineData("")]
    [InlineData("\n")]
    [InlineData("```\n```")]
    [InlineData("---")]
    public void CheckAnswerReaderRejectsNonAnswers(string answer)
    {
        var ex = Assert.Throws<WritingProblemException>(() => ReadChunked(answer, AnswerFormat.Lines));
        Assert.Equal(WritingProblemKind.BadAnswer, ex.Problem.Kind);
    }

    [Fact]
    public void CheckAnswerReaderStreamsSchemaObjectsImmediatelyAndValidatesCompletion()
    {
        var sentences = new[] { "One.", "a | b are here", "Three." };
        var reader = new CheckAnswerReader(AnswerFormat.Schema, sentences);

        Assert.Empty(reader.Add("{\"fixes\":[{\"at\":1,\"corrected\":\"A \\\"}\\\" b\",\"reason\":\"x"));
        var first = reader.Add("\"},{\"at\":3");
        Assert.Equal([new CheckEntry(1, CorrectionKind.Mistake, "A \"}\" b", "x")], first);

        var ex = Assert.Throws<WritingProblemException>(() => reader.End());
        Assert.Equal(WritingProblemKind.BadAnswer, ex.Problem.Kind);

        var full = ReadChunked("{\"fixes\":[{\"at\":2,\"corrected\":\"é你\",\"kind\":\"clarity\",\"reason\":\"\"}]}", AnswerFormat.Schema, sentences);
        Assert.Equal([new CheckEntry(2, CorrectionKind.Clarity, "é你", "")], full);
        Assert.Empty(ReadChunked("{\"fixes\":[]}", AnswerFormat.Schema, sentences));
    }

    // -----------------------------------------------------------------------
    // Spelling & Checker
    // -----------------------------------------------------------------------

    [Theory]
    [InlineData("I like the new office alot.", "en", "I like the new office a lot.")]
    [InlineData("Alot of people came, and noone left.", "en", "A lot of people came, and no one left.")]
    [InlineData("Infact, we met everytime aswell as atleast twice.", "en", "In fact, we met every time as well as at least twice.")]
    [InlineData("Thankyou, bring abit more incase they help eachother alittle.", "en", "Thank you, bring a bit more in case they help each other a little.")]
    [InlineData("The allotment and the abitur are fine.", "en", "The allotment and the abitur are fine.")]
    [InlineData("Das Wort alot ist hier kein englisches Wort.", "de", "Das Wort alto ist hier kein englisches Wort.")]
    public void SpellingSplitsCompoundTyposInEnglishOnly(string text, string lang, string expected)
    {
        var list = new FakeSpellChecker(new Dictionary<string, string> { ["alot"] = "alto" });
        var fixes = Spelling.Fixes(text, lang, EnglishVariant.Any, list);
        Assert.Equal(expected, Spelling.Applied(fixes, text));
    }

    [Fact]
    public void OwnReplacementsPreserveCapitalizationAndHitWholeWordsOnly()
    {
        var omw = new WordList([], [WordReplacement.Create("omw", "on my way")]);
        Assert.Equal("On my way, on my way!", Spelling.Applied(omw.OwnFixes("Omw, omw!"), "Omw, omw!"));
        Assert.Empty(omw.OwnFixes("homework tomw"));

        var pairs = new[] { ("u", "you"), ("r", "are"), ("hw", "homework"), ("im", "I'm"), ("t", "tea") };
        var shortWords = new WordList([], pairs.Select(p => WordReplacement.Create(p.Item1, p.Item2)).ToList());

        Assert.Equal("See https://reddit.com/r/swift and https://example.com/u/ana.",
            Spelling.Applied(shortWords.OwnFixes("See https://reddit.com/r/swift and https://example.com/u/ana."),
                "See https://reddit.com/r/swift and https://example.com/u/ana."));
        Assert.Equal("Mail ana.hw@example.com and run `git log --format=r u` now.",
            Spelling.Applied(shortWords.OwnFixes("Mail ana.hw@example.com and run `git log --format=r u` now."),
                "Mail ana.hw@example.com and run `git log --format=r u` now."));
        Assert.Equal("Hi @im and #im and I'm here.",
            Spelling.Applied(shortWords.OwnFixes("Hi @im and #im and im here."), "Hi @im and #im and im here."));
        Assert.Equal("The U.S. team, the R&D group, IM-4 and a u-turn don't.",
            Spelling.Applied(shortWords.OwnFixes("The U.S. team, the R&D group, IM-4 and a u-turn don't."),
                "The U.S. team, the R&D group, IM-4 and a u-turn don't."));
        Assert.Equal("how are you?", Spelling.Applied(shortWords.OwnFixes("how r u?"), "how r u?"));
        Assert.Equal("you've done it", Spelling.Applied(shortWords.OwnFixes("u've done it"), "u've done it"));

        var regards = new WordList([], [WordReplacement.Create("regards", "Kind regards")]);
        Assert.Equal("Kind regards, Tom", Spelling.Applied(regards.OwnFixes("Kind regards, Tom"), "Kind regards, Tom"));
        Assert.Equal("Kind regards, Tom", Spelling.Applied(regards.OwnFixes("regards, Tom"), "regards, Tom"));
    }

    [Fact]
    public async Task CheckerModelReplacesLocalSpellingAndOkClearsIt()
    {
        var checker = new Checker(new FakeSpellChecker(new Dictionary<string, string> { ["recieved"] = "received" }));
        var model = new FakeTextModel(_ => ["1 | I received ", "it and she likes it. | agreement"]);

        var (results, problem) = await RunCheckAsync(checker, "I recieved it and she like it.", model);
        Assert.Null(problem);
        Assert.Equal([CorrectionKind.Spelling], results[0].Corrections.Select(c => c.Kind));
        Assert.False(results[0].IsComplete);

        var last = results[^1];
        Assert.True(last.IsComplete);
        Assert.Equal([CorrectionKind.Mistake], last.Corrections.Select(c => c.Kind));
        Assert.Equal("I received it and she likes it.", last.Corrections[0].Corrected);
        Assert.Equal("agreement", last.Corrections[0].Reason);

        // When model answers OK, the local spelling fix is cleared.
        var okModel = new FakeTextModel(_ => ["OK"]);
        var (okResults, okProblem) = await RunCheckAsync(checker, "She recieved it well.", okModel);
        Assert.Null(okProblem);
        Assert.Single(okResults[0].Corrections);
        Assert.Empty(okResults[^1].Corrections);
    }

    [Fact]
    public async Task CheckerCachesVerdictsPerModelAndRulesAndOnlyAsksNewSentences()
    {
        var checker = new Checker();
        var model = new FakeTextModel(_ => ["OK"]);

        await RunCheckAsync(checker, "The first one is here. The second one is here.", model);
        await RunCheckAsync(checker, "The first one is here. The second one is here.", model);
        Assert.Single(model.Prompts);

        await RunCheckAsync(checker, "The first one is here. The second one is here. The third one is new.", model);
        Assert.Equal(2, model.Prompts.Count);
        Assert.Contains("[3] The third one is new.", model.Prompts[^1].User);
        Assert.Contains("Check only sentence 3. The others are context.", model.Prompts[^1].User);

        // Different model name asks again
        var otherModel = new FakeTextModel(_ => ["OK"], modelName: "two");
        await RunCheckAsync(checker, "The first one is here.", otherModel);
        Assert.Single(otherModel.Prompts);

        // Different rules ask again on the first model
        var otherRules = new CheckRules { Rules = "No dashes." };
        await RunCheckAsync(checker, "The first one is here.", model, rules: otherRules);
        Assert.Equal(3, model.Prompts.Count);
    }

    [Fact]
    public async Task CheckerHandlesOwnWordsWithoutModelNullModelEmptyRetryAndDismiss()
    {
        var checker = new Checker(new FakeSpellChecker(new Dictionary<string, string> { ["recieved"] = "received" }));

        // Own words are applied before asking the model
        var words = new WordList([], [WordReplacement.Create("omw", "on my way")]);
        var okModel = new FakeTextModel(_ => ["OK"]);
        var (ownResults, _) = await RunCheckAsync(checker, "I am omw to you.", okModel, words: words);
        var ownFix = Assert.Single(ownResults[^1].Corrections);
        Assert.Equal(CorrectionKind.OwnWord, ownFix.Kind);
        Assert.Equal("I am on my way to you.", ownFix.Corrected);
        Assert.Contains("on my way", okModel.Prompts[0].User);

        // Null model still emits local spelling fix, then throws provided problem
        var (localResults, localProblem) = await RunCheckAsync(
            checker, "I recieved it and she was there.", model: null, problem: WritingProblem.NeedsConsent(Provider.Claude));
        Assert.Equal([false], localResults.Select(r => r.IsComplete));
        Assert.Equal("I received it and she was there.", localResults[0].Corrections[0].Corrected);
        Assert.Equal(WritingProblem.NeedsConsent(Provider.Claude), localProblem);

        // Empty response retries once at temperature 0.3; still empty -> BadAnswer
        var emptyModel = new FakeTextModel(_ => ["\n"], modelName: "empty-test");
        var (emptyResults, emptyProblem) = await RunCheckAsync(checker, "I recieved it and she was there.", emptyModel);
        Assert.Equal(WritingProblemKind.BadAnswer, emptyProblem?.Kind);
        Assert.Equal(2, emptyModel.Prompts.Count);
        Assert.Equal(0, emptyModel.Prompts[0].Temperature);
        Assert.Equal(0.3, emptyModel.Prompts[1].Temperature);
        Assert.Equal([false], emptyResults.Select(r => r.IsComplete));

        var retryOk = new FakeTextModel(p => p.Temperature == 0 ? [] : ["OK"], modelName: "retry-ok");
        var (retryResults, retryProblem) = await RunCheckAsync(checker, "I recieved it and she was there.", retryOk);
        Assert.Null(retryProblem);
        Assert.True(retryResults[^1].IsComplete);

        // Dismiss hides both occurrences of duplicate sentences and survives movement, but reappears if sentence changes
        var fixModel = new FakeTextModel(
            p => p.User.Contains("today", StringComparison.Ordinal)
                ? ["1 | He goes home today. | x"]
                : ["1 | He goes home. | x"],
            modelName: "dismiss-test");

        var (dupResults, _) = await RunCheckAsync(checker, "He go home. He go home.", fixModel);
        var dupCards = dupResults[^1].Corrections;
        Assert.Equal(2, dupCards.Count);
        Assert.NotEqual(dupCards[0].Id, dupCards[1].Id);
        Assert.Equal(dupCards[0].BaseId, dupCards[1].BaseId);
        Assert.Single(fixModel.Prompts); // Asked once for duplicate sentence

        checker.Dismiss(dupCards[1]);
        var (afterDismiss, _) = await RunCheckAsync(checker, "Well then. He go home.", fixModel);
        Assert.Empty(afterDismiss[^1].Corrections);

        var (changedResults, _) = await RunCheckAsync(checker, "He go home today.", fixModel);
        Assert.Single(changedResults[^1].Corrections);

        // Text without words asks nobody
        var silent = new FakeTextModel(_ => ["OK"], modelName: "silent");
        var (noWordResults, _) = await RunCheckAsync(checker, "12:30 👍\nhttps://example.com/a", silent);
        Assert.Equal([true], noWordResults.Select(r => r.IsComplete));
        Assert.Empty(silent.Prompts);
    }

    [Fact]
    public async Task CheckerContextIgnoredAndCheckWindowBatchingAndParallelWidth()
    {
        var checker = new Checker();
        var ctxModel = new FakeTextModel(p =>
            p.User.Contains("Check only", StringComparison.Ordinal)
                ? ["1 | The first one was here. | x"]
                : ["OK"]);

        await RunCheckAsync(checker, "The first one is here.", ctxModel);
        var (ctxResults, _) = await RunCheckAsync(checker, "The first one is here. The second one is here.", ctxModel);
        Assert.Empty(ctxResults[^1].Corrections);

        // CheckWindow batching
        var windows = CheckWindow.Windows(Enumerable.Range(0, 90).ToArray(), Enumerable.Repeat(20, 90).ToArray());
        Assert.Equal([40, 40, 10], windows.Select(w => w.Asked.Count));
        Assert.Equal(38, windows[1].Places[0]);
        Assert.Equal(80, windows[1].Places[^1]);
        Assert.Equal(3, windows[1].Asked[0]);

        var longWindows = CheckWindow.Windows([0, 1, 2], [3000, 3000, 9000]);
        Assert.Equal([1, 1, 1], longWindows.Select(w => w.Asked.Count));

        // Parallel Width = 2 runs two windows concurrently (barrier would deadlock if sequential)
        using var barrier = new SemaphoreSlim(0, 2);
        var arrived = 0;
        var parallelModel = new FakeTextModel(
            async (_, ct) =>
            {
                if (Interlocked.Increment(ref arrived) == 2) barrier.Release(2);
                await barrier.WaitAsync(TimeSpan.FromSeconds(5), ct);
                return ["OK"];
            },
            width: 2,
            modelName: "parallel");

        var eightySentences = string.Join(' ', Enumerable.Range(0, 80).Select(i => $"Sentence number {i} stands here."));
        var (parResults, parProblem) = await RunCheckAsync(new Checker(), eightySentences, parallelModel);
        Assert.Null(parProblem);
        Assert.True(parResults[^1].IsComplete);
        Assert.Equal(2, parallelModel.Prompts.Count);
    }

    // -----------------------------------------------------------------------
    // AnswerCleaner
    // -----------------------------------------------------------------------

    private static (List<string> Steps, string Last) CleanStream(
        string answer,
        string source = "Hello there",
        bool keepsQuotes = false)
    {
        var cleaner = new AnswerCleaner(source, keepsQuotes);
        var steps = new List<string>();
        for (var len = 1; len <= Math.Max(1, answer.Length); len++)
        {
            steps.Add(cleaner.Clean(answer[..Math.Min(len, answer.Length)], isOver: false));
        }
        return (steps, cleaner.Clean(answer, isOver: true));
    }

    [Theory]
    [InlineData("\n\n  Hi you", "Hi you")]
    [InlineData("<text>\nHi you\n</text>", "Hi you")]
    [InlineData("Hi you\n</text>", "Hi you")]
    [InlineData("<new_text>\nHi you\n</new_text>", "Hi you")]
    [InlineData("<Answer>Hi you</Answer>", "Hi you")]
    [InlineData("```text\nHi you\n```", "Hi you")]
    [InlineData("```\nHi you\n```\n", "Hi you")]
    [InlineData("\"Hi you\"", "Hi you")]
    [InlineData("“Hi you”", "Hi you")]
    [InlineData("Hi you \n", "Hi you")]
    public void AnswerCleanerStripsWrappersMonotonicallyDuringStreaming(string answer, string expected)
    {
        var (steps, last) = CleanStream(answer);
        Assert.Equal(expected, last);
        foreach (var step in steps)
        {
            Assert.StartsWith(step, expected, StringComparison.Ordinal);
        }
    }

    [Fact]
    public void AnswerCleanerKeepsSourceMarkersMultiCodeBlocksHtmlAndPartialQuotes()
    {
        // Partial quotes stay
        Assert.Equal("\"Yes\" is what she said", CleanStream("\"Yes\" is what she said").Last);
        Assert.Equal("He said \"yes\"", CleanStream("He said \"yes\"").Last);

        // Source had quotes/fences/tags -> keep them
        Assert.Equal("\"Hi you\"", CleanStream("\"Hi you\"", source: "\"Hello there\"").Last);
        Assert.Equal("```\nlet a = 1\n```", CleanStream("```\nlet a = 1\n```", source: "```\nlet a=1\n```").Last);
        Assert.Equal("<b>Hi</b>", CleanStream("<b>Hi</b>", source: "<b>Hello</b>").Last);
        Assert.Equal("use <text> here", CleanStream("use <text> here", source: "Use <text> here").Last);

        // Code with prose after or multiple code blocks keeps fences
        foreach (var prose in new[]
        {
            "```bash\nls -la\n```\n\nThis lists all files.",
            "```\none\n```\n```\ntwo\n```",
            "```js\nlet a = 1\n```\nand more",
            "```sh\nls -la\n  ```\n\nThis lists all files.",
            "```py\nx = 'a\n    ```json'\n```\n\nThis sets x."
        })
        {
            Assert.Equal(prose, CleanStream(prose).Last);
        }

        // Single outer markdown block containing inner code block strips outer fence only
        Assert.Equal("# T\n```js\nx\n```\nmore", CleanStream("```markdown\n# T\n```js\nx\n```\nmore\n```").Last);
        Assert.Equal("Hi you", CleanStream("```\nHi you").Last);

        // HTML tags and keepsQuotes
        foreach (var html in new[] { "<p>Hi you</p>", "<p>Hi</p>\n<p>you</p>", "<ul>\n<li>Hi</li>\n</ul>", "<note>Hi you</note>" })
        {
            Assert.Equal(html, CleanStream(html).Last);
            Assert.Equal(html, CleanStream($"```html\n{html}\n```").Last);
        }
        Assert.Equal("\"Hi you\"", CleanStream("\"Hi you\"", keepsQuotes: true).Last);

        // Translations keep localized quotes when source had quotes
        Assert.Equal("“明天见”", CleanStream("“明天见”", source: "\"See you tomorrow\"").Last);
        Assert.Equal("„Bis morgen“", CleanStream("„Bis morgen“", source: "\"See you tomorrow\"").Last);
        Assert.Equal("「また明日」", CleanStream("「また明日」", source: "“See you tomorrow”").Last);
        Assert.Equal("« À demain »", CleanStream("« À demain »", source: "“See you tomorrow”").Last);

        // Less-than signs are not tags
        Assert.Equal("<3 you too", CleanStream("<3 you too").Last);
        Assert.Equal("< 5 minutes", CleanStream("< 5 minutes").Last);
        Assert.Equal("5 < 7 is right", CleanStream("5 < 7 is right").Last);
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    private static async Task<(List<CheckResult> Results, WritingProblem? Problem)> RunCheckAsync(
        Checker checker,
        string text,
        ITextModel? model,
        WritingProblem? problem = null,
        CheckRules? rules = null,
        WordList? words = null)
    {
        words ??= new WordList();
        rules ??= new CheckRules { Keep = words.Keep };
        var results = new List<CheckResult>();
        try
        {
            await foreach (var r in checker.CheckAsync(text, rules, words, model, problem))
                results.Add(r);
            return (results, null);
        }
        catch (WritingProblemException wpe)
        {
            return (results, wpe.Problem);
        }
    }

    private sealed class FakeSpellChecker : ISpellChecker
    {
        private readonly Dictionary<string, string> _map;
        public FakeSpellChecker(Dictionary<string, string> map) => _map = map;

        public IReadOnlyList<WordFix> Fixes(string text, string language, EnglishVariant english)
        {
            var fixes = new List<WordFix>();
            foreach (var (from, to) in _map)
            {
                var idx = text.IndexOf(from, StringComparison.Ordinal);
                if (idx >= 0) fixes.Add(new WordFix(new TextRange(idx, from.Length), to));
            }
            return fixes;
        }
    }

    private sealed class FakeTextModel : ITextModel
    {
        private readonly Func<PromptSpec, CancellationToken, Task<IReadOnlyList<string>>> _handler;
        private readonly string _name;
        private readonly object _lock = new();
        private readonly List<PromptSpec> _prompts = [];

        public Provider Provider => Provider.Portato;
        public AnswerFormat Format { get; }
        public int Width { get; }

        public IReadOnlyList<PromptSpec> Prompts
        {
            get { lock (_lock) return _prompts.ToList(); }
        }

        public FakeTextModel(
            Func<PromptSpec, IReadOnlyList<string>> handler,
            AnswerFormat format = AnswerFormat.Lines,
            int width = 1,
            string modelName = "one")
            : this((p, _) => Task.FromResult(handler(p)), format, width, modelName)
        {
        }

        public FakeTextModel(
            Func<PromptSpec, CancellationToken, Task<IReadOnlyList<string>>> handler,
            AnswerFormat format = AnswerFormat.Lines,
            int width = 1,
            string modelName = "one")
        {
            _handler = handler;
            Format = format;
            Width = width;
            _name = modelName;
        }

        public string NameFor(PromptTask task) => _name;

        public Task<IReadOnlyList<ModelInfo>> ModelsAsync(CancellationToken cancellationToken = default) =>
            Task.FromResult<IReadOnlyList<ModelInfo>>([]);

        public async IAsyncEnumerable<string> AnswerAsync(
            PromptSpec prompt,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            lock (_lock) _prompts.Add(prompt);
            var pieces = await _handler(prompt, cancellationToken);
            foreach (var piece in pieces)
            {
                cancellationToken.ThrowIfCancellationRequested();
                yield return piece;
            }
        }
    }
}
