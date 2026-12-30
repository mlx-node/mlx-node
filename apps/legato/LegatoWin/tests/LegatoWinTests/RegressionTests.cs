using LegatoCore.Check;
using LegatoCore.Model;
using LegatoCore.Text;
using Xunit;

namespace LegatoWinTests;

public class RegressionTests
{
    [Fact]
    public void SharedChineseCharactersRespectTraditionalDeviceLanguage()
    {
        Assert.Equal("zh-Hant", Languages.Detect("我知道了", ["en-US", "zh-Hant-TW"]));
        Assert.Equal("zh-Hans", Languages.Detect("我知道了", ["en-US", "zh-Hans-CN"]));
    }

    [Fact]
    public void ShortEnglishDetectionRejectsCrossLanguageTranslationInGuards()
    {
        Assert.Equal("en", Languages.Detect("The winter is cold.", []));
        Assert.Equal("en", Languages.Detect("That is good.", []));
        Assert.Equal("en", Languages.Detect("I recieved it.", ["zh-CN"]));

        var guards = new Guards();
        var s1 = Sentence.Split("Der Winter ist kalt.").Single();
        var s2 = Sentence.Split("Das ist gut.").Single();
        Assert.Null(guards.Corrected(s1, "The winter is cold.", CorrectionKind.Mistake));
        Assert.Null(guards.Corrected(s2, "That is good.", CorrectionKind.Mistake));
    }

    [Fact]
    public void SentenceSplitHandlesDottedAbbreviationsEllipsisAndGermanQuotes()
    {
        var pm = Sentence.Split("See Dr. Reyes at 3 p.m. today. Thanks");
        Assert.Equal(["See Dr. Reyes at 3 p.m. today.", "Thanks"], pm.Select(s => s.Text).ToArray());

        var ellipsis = Sentence.Split("wait… i forgot it.");
        Assert.Equal(["wait… i forgot it."], ellipsis.Select(s => s.Text).ToArray());

        var german = Sentence.Split("Er sagte: „Ich komme morgen.“ Dann ging er.");
        Assert.Equal(["Er sagte: „Ich komme morgen.“", "Dann ging er."], german.Select(s => s.Text).ToArray());
    }
}
