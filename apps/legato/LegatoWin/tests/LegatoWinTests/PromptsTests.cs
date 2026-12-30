using System.Text.Json.Nodes;
using LegatoCore.Model;
using LegatoCore.Prompts;
using Xunit;

namespace LegatoWinTests;

public sealed class PromptsTests
{
    // -----------------------------------------------------------------------
    // Built-in 11 actions & WithEachBuiltin
    // -----------------------------------------------------------------------

    [Fact]
    public void DefaultsHave11BuiltinsInShippingOrder()
    {
        var defaults = DefaultActions.Defaults;
        Assert.Equal(11, defaults.Count);
        Assert.Equal(
            ["improve", "shorten", "friendly", "formal", "confident", "simple", "write", "translate", "tone", "explain", "define"],
            defaults.Select(a => a.Id));
        Assert.Equal(defaults, WritingAction.Defaults);
    }

    [Fact]
    public void EachWritingActionHasUniqueKeywordAndReadingActionsHaveNone()
    {
        var writing = WritingAction.Defaults.Where(a => !a.IsForReading).ToList();
        var keywords = writing.Select(a => a.Keyword).ToList();

        Assert.DoesNotContain(null, keywords);
        Assert.Equal(keywords.Count, keywords.Distinct(StringComparer.Ordinal).Count());

        var reading = WritingAction.Defaults.Where(a => a.IsForReading).ToList();
        Assert.Equal(["explain", "define"], reading.Select(a => a.Id));
        Assert.All(reading, a =>
        {
            Assert.Null(a.Keyword);
            Assert.Equal(ActionResult.Note, a.Result);
            Assert.False(a.IsOfferedForWriting);
            Assert.True(a.IsOffered);
        });
    }

    [Fact]
    public void WritingActionPropertiesAndOriginalWork()
    {
        var shorten = WritingAction.Standard(ActionBuiltin.Shorten);
        Assert.Equal(ActionBuiltin.Shorten, shorten.Builtin);
        Assert.True(shorten.IsWhole);
        Assert.Equal("Shorten", shorten.ShownName);
        Assert.Equal(Tone.Warning, shorten.Tone);
        Assert.Null(shorten.Original);

        // Toggling IsOn is not treated as an instruction/property modification.
        var off = shorten with { IsOn = false };
        Assert.Null(off.Original);
        Assert.False(off.IsOffered);

        var edited = off with { Instruction = "Cut it in half." };
        Assert.NotNull(edited.Original);
        Assert.Equal(shorten.Instruction, edited.Original!.Instruction);
        Assert.False(edited.Original.IsOn);

        // Custom action has no Original, and blank name falls back to "No name".
        var custom = new WritingAction("custom-1", "   ", Instruction: "");
        Assert.Null(custom.Builtin);
        Assert.Null(custom.Original);
        Assert.Equal("No name", custom.ShownName);
        Assert.False(custom.IsWhole);
        Assert.False(custom.IsOffered);
        Assert.Equal(Tone.Neutral, custom.Tone);

        Assert.Equal(Tone.Info, WritingAction.Standard(ActionBuiltin.Translate).Tone);
        Assert.Equal(Tone.Violet, WritingAction.Standard(ActionBuiltin.Explain).Tone);
        Assert.Equal(Tone.Violet, WritingAction.Standard(ActionBuiltin.Define).Tone);
        Assert.Equal(Tone.Success, WritingAction.Standard(ActionBuiltin.Improve).Tone);
    }

    [Fact]
    public void WithEachBuiltinRestoresMissingBuiltinsAfterPredecessorAndDeduplicates()
    {
        // Remove Shorten (index 1) -> reinserted right after Improve.
        var saved = DefaultActions.Defaults.Where(a => a.Id != "shorten").ToList();
        var restored = WritingAction.WithEachBuiltin(saved);
        Assert.Equal(11, restored.Count);
        Assert.Equal(ActionBuiltin.Shorten, restored[1].Builtin);

        // Pre-reading file where user moved Tone to index 0 -> Explain and Define insert right after Tone.
        var withoutReading = DefaultActions.Defaults.Where(a => !a.IsForReading).ToList();
        var tone = withoutReading[^1];
        withoutReading.RemoveAt(withoutReading.Count - 1);
        withoutReading.Insert(0, tone);

        var migrated = WritingAction.WithEachBuiltin(withoutReading);
        Assert.Equal(["tone", "explain", "define", "improve"], migrated.Take(4).Select(a => a.Id));

        // Duplicate IDs are deduplicated keeping the first occurrence, and custom actions are preserved.
        var custom = WritingAction.Create("Rhyme", "Make it rhyme.", id: "rhyme");
        var withDup = new[] { custom, custom with { Name = "Duplicate" }, WritingAction.Standard(ActionBuiltin.Improve) };
        var deduped = WritingAction.WithEachBuiltin(withDup);
        Assert.Equal(12, deduped.Count);
        Assert.Equal("Rhyme", deduped.Single(a => a.Id == "rhyme").Name);
    }

    // -----------------------------------------------------------------------
    // CheckPrompt.System
    // -----------------------------------------------------------------------

    [Fact]
    public void CheckPromptSystemStandardLinesVsSchema()
    {
        var rules = new CheckRules { Level = CheckLevel.Standard, ExplainIn = "de" };

        var lines = CheckPrompt.System(rules, AnswerFormat.Lines);
        Assert.Contains("number | the whole sentence, corrected | reason", lines);
        Assert.Contains("in German.", lines);
        Assert.Contains("answer only: OK", lines);
        Assert.DoesNotContain("kind \"clarity\"", lines);
        Assert.DoesNotContain("mistake or clarity", lines);
        Assert.Contains("Keep the variant of the language", lines);

        var schema = CheckPrompt.System(rules, AnswerFormat.Schema);
        Assert.Contains("- at: the number of the sentence.", schema);
        Assert.Contains("When the whole text has no mistake, the list is empty.", schema);
        Assert.Contains("in German.", schema);
        Assert.DoesNotContain("kind mistake,", schema);
    }

    [Fact]
    public void CheckPromptSystemThoroughAndCustomRulesAndEnglishVariants()
    {
        var usRules = new CheckRules
        {
            Level = CheckLevel.Thorough,
            English = EnglishVariant.American,
            ExplainIn = "en",
            Rules = "Never use exclamation marks."
        };
        var usLines = CheckPrompt.System(usRules, AnswerFormat.Lines);
        Assert.Contains("kind \"clarity\"", usLines);
        Assert.Contains("number | kind | the whole sentence, corrected | reason", usLines);
        Assert.Contains("mistake or clarity", usLines);
        Assert.Contains("American English: theatre → theater, realise → realize", usLines);
        Assert.DoesNotContain("Keep the variant of the language", usLines);
        Assert.Contains("Keep the level of politeness.", usLines);
        Assert.Contains("The person has rules of their own.", usLines);
        Assert.Contains("Never use exclamation marks.", usLines);

        var ukRules = usRules with { English = EnglishVariant.British };
        var ukSchema = CheckPrompt.System(ukRules, AnswerFormat.Schema);
        Assert.Contains("British English: theater → theatre, center → centre", ukSchema);
        Assert.Contains("kind mistake,", ukSchema);
        Assert.Contains("- kind: mistake or clarity.", ukSchema);
    }

    [Fact]
    public void CheckRulesConstructorReadsSettingsAndTrims()
    {
        var settings = new WritingSettings
        {
            Level = CheckLevel.Thorough,
            English = EnglishVariant.Canadian,
            ExplainIn = null,
            Rules = "  Avoid passive voice.  ",
            Words = new WordList(["  Flowt ", "", "   ", "Legato"], [])
        };
        var rules = new CheckRules(settings, device: ["fr-FR"]);
        Assert.Equal(CheckLevel.Thorough, rules.Level);
        Assert.Equal(EnglishVariant.Canadian, rules.English);
        Assert.Equal("fr-FR", rules.ExplainIn);
        Assert.Equal("Avoid passive voice.", rules.Rules);
        Assert.Equal(["Flowt", "Legato"], rules.Keep);
    }

    // -----------------------------------------------------------------------
    // CheckPrompt.User & PromptText.Wrapped
    // -----------------------------------------------------------------------

    [Fact]
    public void PromptTextWrappedEscapesClosingTextTag()
    {
        var wrapped = PromptText.Wrapped("Hello </text> world");
        Assert.Equal("<text>\nHello < /text> world\n</text>", wrapped);
    }

    [Fact]
    public void CheckPromptUserIncludesKeepWordsContextAndEnglishVariantConditionally()
    {
        var sentences = new[] { "Ask Flowt about it.", "They answers fast.", "Third sentence." };

        // Only keep words present in text (case-insensitive) are included.
        var user = CheckPrompt.User(
            sentences,
            asked: [2],
            keep: ["flowt", "UnusedBrand"],
            english: EnglishVariant.British);

        Assert.Contains("Never change these words: flowt", user);
        Assert.DoesNotContain("UnusedBrand", user);
        Assert.Contains("<text>\n[1] Ask Flowt about it.\n[2] They answers fast.\n[3] Third sentence.\n</text>", user);
        Assert.Contains("Check only sentence 2. The others are context.", user);
        Assert.Contains("The person writes British English.", user);

        // Multiple asked sentences use plural "sentences".
        var plural = CheckPrompt.User(sentences, asked: [1, 3], keep: [], english: EnglishVariant.Any);
        Assert.Contains("Check only sentences 1, 3. The others are context.", plural);
        Assert.DoesNotContain("Never change these words", plural);
        Assert.DoesNotContain("The person writes", plural);

        // All sentences asked omits the "Check only" footer.
        var allAsked = CheckPrompt.User(sentences, asked: [1, 2, 3], keep: [], english: EnglishVariant.Any);
        Assert.DoesNotContain("Check only", allAsked);

        // Pure non-ASCII text omits the English variant footer even when EnglishVariant is set.
        var cjkUser = CheckPrompt.User(["明天见。"], asked: [1], keep: [], english: EnglishVariant.American);
        Assert.DoesNotContain("American English", cjkUser);
    }

    // -----------------------------------------------------------------------
    // CheckPrompt.AnswerSchema
    // -----------------------------------------------------------------------

    [Fact]
    public void CheckPromptAnswerSchemaMatchesStandardAndThorough()
    {
        var standard = CheckPrompt.AnswerSchema(CheckLevel.Standard);
        Assert.Equal("object", standard["type"]?.GetValue<string>());
        Assert.False(standard["additionalProperties"]?.GetValue<bool>());
        Assert.Equal(["fixes"], standard["required"]!.AsArray().Select(n => n!.GetValue<string>()));

        var stdItem = standard["properties"]!["fixes"]!["items"]!.AsObject();
        var stdProps = stdItem["properties"]!.AsObject();
        Assert.True(stdProps.ContainsKey("at"));
        Assert.True(stdProps.ContainsKey("corrected"));
        Assert.True(stdProps.ContainsKey("reason"));
        Assert.False(stdProps.ContainsKey("kind"));
        Assert.Equal(["at", "corrected", "reason"], stdItem["required"]!.AsArray().Select(n => n!.GetValue<string>()));

        var thorough = CheckPrompt.AnswerSchema(CheckLevel.Thorough);
        var thItem = thorough["properties"]!["fixes"]!["items"]!.AsObject();
        var thProps = thItem["properties"]!.AsObject();
        Assert.True(thProps.ContainsKey("kind"));
        Assert.Equal(["mistake", "clarity"], thProps["kind"]!["enum"]!.AsArray().Select(n => n!.GetValue<string>()));
        Assert.Equal(["at", "corrected", "kind", "reason"], thItem["required"]!.AsArray().Select(n => n!.GetValue<string>()));
    }

    // -----------------------------------------------------------------------
    // RewritePrompt.System (all 5 frames)
    // -----------------------------------------------------------------------

    [Fact]
    public void RewritePromptSystemUsesAllFiveFrames()
    {
        var settings = new WritingSettings
        {
            English = EnglishVariant.British,
            Rules = "Stay concise.",
            Words = new WordList(["Portato", ""], [])
        };

        // 1. NewTextFrame (standard rewrite)
        var newText = RewritePrompt.System(WritingAction.Standard(ActionBuiltin.Improve), settings, ["en"]);
        Assert.Contains("You are the writing assistant inside a keyboard.", newText);
        Assert.Contains("Three examples of the size of a change:", newText);
        Assert.Contains("- When you write English, write British English.", newText);
        Assert.Contains("- Never change these words: Portato", newText);
        Assert.Contains("The person has rules of their own. Follow them too:\nStay concise.", newText);

        // 2. SoundFrame (Tone builtin)
        var sound = RewritePrompt.System(WritingAction.Standard(ActionBuiltin.Tone), new WritingSettings(), ["en"]);
        Assert.Contains("answer the person with a short note about the text.", sound);
        Assert.Contains("Speak to the person who wrote the text.", sound);

        // 3. NoteFrame (custom note action)
        var customNote = WritingAction.Create("Summarize", "Summarize in one sentence.", result: ActionResult.Note);
        var note = RewritePrompt.System(customNote, new WritingSettings(), ["en"]);
        Assert.Contains("You help a person with a text. They marked it in a page", note);
        Assert.Contains("Do not guess whether they wrote the text or got it", note);

        // 4. TranslationFrame (action with {language})
        var translate = RewritePrompt.System(WritingAction.Standard(ActionBuiltin.Translate), new WritingSettings(), ["en"]);
        Assert.Contains("You are a translator.", translate);
        Assert.Contains("Translate the sense and not the words.", translate);

        // 5a. ReadingFrame + MeaningPart (Explain)
        var explain = RewritePrompt.System(WritingAction.Standard(ActionBuiltin.Explain), new WritingSettings(), ["en"]);
        Assert.Contains("You help a person who reads.", explain);
        Assert.Contains("An answer is as long as the text is hard.", explain);
        Assert.DoesNotContain("harbor /ˈhɑːrbər/, noun", explain);

        // 5b. ReadingFrame + DictionaryPart + LinesPart (Define for English reader -> no ForeignPart)
        var defineEn = RewritePrompt.System(WritingAction.Standard(ActionBuiltin.Define), new WritingSettings { ExplainIn = "en-US" }, ["en"]);
        Assert.Contains("You help a person who reads.", defineEn);
        Assert.Contains("harbor /ˈhɑːrbər/, noun", defineEn);
        Assert.Contains("- Line 1 starts with the word itself", defineEn);
        Assert.DoesNotContain("For a person who reads Chinese", defineEn);

        // 5c. ReadingFrame + DictionaryPart + ForeignPart + LinesPart (Define for non-English reader)
        var defineZh = RewritePrompt.System(WritingAction.Standard(ActionBuiltin.Define), new WritingSettings { ExplainIn = "zh-Hans" }, ["zh-Hans"]);
        Assert.Contains("harbor /ˈhɑːrbər/, noun", defineZh);
        Assert.Contains("For a person who reads Chinese", defineZh);
        Assert.Contains("- Line 1 starts with the word itself", defineZh);
    }

    // -----------------------------------------------------------------------
    // RewritePrompt.User, IsPiece, CjkPunctuationMarks, TaskInUser
    // -----------------------------------------------------------------------

    [Theory]
    [InlineData("a lot of", ActionBuiltin.Formal, true)]
    [InlineData("brisk", ActionBuiltin.Improve, true)]
    [InlineData("one two three four five", ActionBuiltin.Shorten, true)]
    [InlineData("one two three four five six", ActionBuiltin.Shorten, false)]
    [InlineData("A full sentence.", ActionBuiltin.Improve, false)]
    [InlineData("Wait!", ActionBuiltin.Friendly, false)]
    [InlineData("Really?", ActionBuiltin.Confident, false)]
    [InlineData("line one\nline two", ActionBuiltin.Simple, false)]
    [InlineData("a lot of", ActionBuiltin.Write, false)]
    [InlineData("a lot of", ActionBuiltin.Translate, false)]
    [InlineData("a lot of", ActionBuiltin.Explain, false)]
    [InlineData("this phrase is way over forty bytes long!", ActionBuiltin.Improve, false)]
    public void IsPieceHeuristicMatchesRules(string text, ActionBuiltin builtin, bool expected)
    {
        Assert.Equal(expected, RewritePrompt.IsPiece(text, WritingAction.Standard(builtin)));
    }

    [Fact]
    public void RewritePromptUserHandlesPieceOcrEarlierRejectedAndCjkMarks()
    {
        var settings = new WritingSettings { TranslateTo = "zh-Hans", ExplainIn = "ja" };

        // Piece hint + earlier rejected answers (capped at last 3)
        var earlier = new[] { "first", "second", "third", "fourth" };
        var pieceUser = RewritePrompt.User(
            WritingAction.Standard(ActionBuiltin.Formal),
            "a lot of",
            earlier,
            settings,
            device: ["en"]);

        Assert.Contains("<text>\na lot of\n</text>", pieceUser);
        Assert.Contains("The text can be a word or a piece out of the middle of a sentence.", pieceUser);
        Assert.Contains("The person did not take these answers.", pieceUser);
        Assert.DoesNotContain("<answer>\nfirst\n</answer>", pieceUser);
        Assert.Contains("<answer>\nsecond\n</answer>", pieceUser);
        Assert.Contains("<answer>\nthird\n</answer>", pieceUser);
        Assert.Contains("<answer>\nfourth\n</answer>", pieceUser);

        // OCR picture hint + translation into zh-Hans (CjkPunctuationMarks included, "same line breaks" omitted)
        var ocrUser = RewritePrompt.User(
            WritingAction.Standard(ActionBuiltin.Translate),
            "Hello world from a screenshot.",
            [],
            settings,
            new RunOptions(IsFromPicture: true),
            device: ["en"]);

        Assert.Contains("The text was read from a picture.", ocrUser);
        Assert.Contains("Translate the text into Chinese (Simplified).", ocrUser);
        Assert.DoesNotContain("with the same line breaks", ocrUser);
        Assert.Contains("Between words write ，。：（）？！", ocrUser);

        // Non-picture translation keeps line breaks instruction
        var normalTranslate = RewritePrompt.User(
            WritingAction.Standard(ActionBuiltin.Translate),
            "Hello world.",
            [],
            settings,
            device: ["en"]);
        Assert.Contains("with the same line breaks", normalTranslate);

        // Blank text writes placeholder instead of <text>
        var blankUser = RewritePrompt.User(
            WritingAction.Standard(ActionBuiltin.Write),
            "   \n  ",
            [],
            settings,
            device: ["en"]);
        Assert.Contains("There is no text yet. Write the one that the task asks for.", blankUser);
        Assert.DoesNotContain("<text>", blankUser);

        // Explicit From option tells the model to read as that language
        var explicitFrom = RewritePrompt.User(
            WritingAction.Standard(ActionBuiltin.Improve),
            "Hallo",
            [],
            settings,
            new RunOptions(From: "de"),
            device: ["en"]);
        Assert.Contains("The person says that the text is in German. Read each word as German.", explicitFrom);

        // Explain in Japanese includes Japanese CJK punctuation mark "、"
        var explainJa = RewritePrompt.User(
            WritingAction.Standard(ActionBuiltin.Explain),
            "ASAP",
            [],
            settings,
            device: ["en"]);
        Assert.Contains("The person reads Japanese. Answer with the explanation only, in Japanese.", explainJa);
        Assert.Contains("Between words write 、。：（）？！", explainJa);

        // Define footer
        var defineJa = RewritePrompt.User(
            WritingAction.Standard(ActionBuiltin.Define),
            "harbor",
            [],
            settings,
            device: ["en"]);
        Assert.Contains("Answer with the four lines only.", defineJa);

        // Tone footer
        var toneJa = RewritePrompt.User(
            WritingAction.Standard(ActionBuiltin.Tone),
            "Send it now.",
            [],
            settings,
            device: ["en"]);
        Assert.Contains("Answer with the note only, in Japanese.", toneJa);
    }

    [Theory]
    [InlineData("zh-Hans", "，")]
    [InlineData("zh-Hant", "，")]
    [InlineData("zh-TW", "，")]
    [InlineData("ja", "、")]
    [InlineData("ja-JP", "、")]
    [InlineData("en", "")]
    [InlineData("ko", "")]
    public void CjkPunctuationMarksMatchLanguage(string lang, string expectedComma)
    {
        var marks = RewritePrompt.CjkPunctuationMarks(lang);
        if (string.IsNullOrEmpty(expectedComma))
        {
            Assert.Equal("", marks);
        }
        else
        {
            Assert.Contains($"Between words write {expectedComma}。：（）？！", marks);
            Assert.Contains("21:30", marks);
        }
    }

    [Fact]
    public void TaskInUserExtractsTaskPrefixAndHandlesEdgeCases()
    {
        var user = RewritePrompt.User(
            WritingAction.Standard(ActionBuiltin.Improve),
            "Some text here.",
            [],
            new WritingSettings(),
            device: ["en"]);

        var taskPrefix = RewritePrompt.TaskInUser(user);
        Assert.StartsWith("The task: Make the text clear and natural to read.", taskPrefix);
        Assert.True(taskPrefix.Length <= "The task: ".Length + 60);
        Assert.DoesNotContain('\n', taskPrefix);

        // Stops at newline when task is short
        var shortUser = "<text>\nHi\n</text>\n\nThe task: Short task\n\nFooter";
        Assert.Equal("The task: Short task", RewritePrompt.TaskInUser(shortUser));

        // Missing marker falls back to "The task: "
        Assert.Equal("The task: ", RewritePrompt.TaskInUser("No task marker here"));
    }
}
