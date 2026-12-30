using System.Security.Cryptography;
using System.Text;
using LegatoCore.Text;

namespace LegatoCore.Model;

/// <summary>A range in UTF-16 code units (equivalent to Foundation.NSRange).</summary>
public readonly record struct TextRange(int Location, int Length)
{
    public int End => Location + Length;

    public bool Intersects(TextRange other)
    {
        var start = Math.Max(Location, other.Location);
        var end = Math.Min(End, other.End);
        return end > start;
    }

    public TextRange? Intersection(TextRange other)
    {
        var start = Math.Max(Location, other.Location);
        var end = Math.Min(End, other.End);
        return end > start ? new TextRange(start, end - start) : null;
    }

    public bool FitsIn(string text) => Location >= 0 && Length >= 0 && End <= text.Length;

    public string SubstringOf(string text) => text.Substring(Location, Length);
}

/// <summary>The smallest change of a text. Range is in UTF-16 units of the checked text.</summary>
public sealed record TextEdit(TextRange Range, string Original, string Replacement);

public enum CorrectionKind
{
    /// <summary>Grammar, spelling or punctuation, from the model.</summary>
    Mistake,
    /// <summary>A clearer wording, from the model.</summary>
    Clarity,
    /// <summary>A word that the system spelling list does not know.</summary>
    Spelling,
    /// <summary>One of the person's own WordList.Replacements.</summary>
    OwnWord
}

public enum DiffChange
{
    Same,
    Removed,
    Added
}

/// <summary>A run of the sentence before or after the change, for a view that shows both.</summary>
public sealed record DiffPiece(DiffChange Change, string Text)
{
    /// <summary>
    /// The runs of <paramref name="newText"/> against <paramref name="oldText"/>, for a view of the changes.
    /// Empty when the two have too little in common, or are too long to compare while a person waits.
    /// </summary>
    public static IReadOnlyList<DiffPiece> Changes(string oldText, string newText)
    {
        if (Math.Max(oldText.Length, newText.Length) > 8000 || WordDiff.Likeness(oldText, newText) < 0.3)
            return [];
        return new WordDiff(oldText, newText).Pieces;
    }
}

/// <summary>One sentence with something to fix.</summary>
public sealed record Correction(
    string Id,
    CorrectionKind Kind,
    TextRange Range,
    string Original,
    string Corrected,
    string Reason,
    IReadOnlyList<DiffPiece> Pieces,
    IReadOnlyList<TextEdit> Edits)
{
    /// <summary>The id without the number that a second card for the same sentence has in one text.</summary>
    public string BaseId
    {
        get
        {
            var hash = Id.IndexOf('#');
            return hash >= 0 ? Id[..hash] : Id;
        }
    }

    /// <summary>Two sentences with the same words have the same Id.</summary>
    public string Place => $"{Id}@{Range.Location}";

    /// <summary>Stable SHA-256 based id from original + NUL + corrected (first 12 bytes in base36 joined with '-').</summary>
    public static string CreateId(string original, string corrected)
    {
        var bytes = SHA256.HashData(Encoding.UTF8.GetBytes($"{original}\0{corrected}"));
        var parts = new string[12];
        for (var i = 0; i < 12; i++)
            parts[i] = ToBase36(bytes[i]);
        return string.Join('-', parts);
    }

    private static string ToBase36(byte value)
    {
        const string digits = "0123456789abcdefghijklmnopqrstuvwxyz";
        if (value == 0) return "0";
        Span<char> buf = stackalloc char[3];
        var pos = buf.Length;
        int n = value;
        while (n > 0)
        {
            buf[--pos] = digits[n % 36];
            n /= 36;
        }
        return new string(buf[pos..]);
    }

    internal static Correction FromSentence(Sentence sentence, string corrected, CorrectionKind kind, string reason)
    {
        var diff = new WordDiff(sentence.Text, corrected, sentence.Range.Location);
        return new Correction(
            Id: CreateId(sentence.Text, corrected),
            Kind: kind,
            Range: sentence.Range,
            Original: sentence.Text,
            Corrected: corrected,
            Reason: reason,
            Pieces: diff.Pieces,
            Edits: diff.Edits);
    }

    public bool Equals(Correction? other)
    {
        if (ReferenceEquals(this, other)) return true;
        if (other is null) return false;
        return Id == other.Id
            && Kind == other.Kind
            && Range == other.Range
            && Original == other.Original
            && Corrected == other.Corrected
            && Reason == other.Reason
            && Pieces.SequenceEqual(other.Pieces)
            && Edits.SequenceEqual(other.Edits);
    }

    public override int GetHashCode() => HashCode.Combine(Id, Kind, Range, Original, Corrected, Reason);
}

public sealed record CheckResult(string Text, IReadOnlyList<Correction> Corrections, bool IsComplete)
{
    public bool Equals(CheckResult? other)
    {
        if (ReferenceEquals(this, other)) return true;
        if (other is null) return false;
        return Text == other.Text
            && IsComplete == other.IsComplete
            && Corrections.SequenceEqual(other.Corrections);
    }

    public override int GetHashCode() => HashCode.Combine(Text, Corrections.Count, IsComplete);
}
