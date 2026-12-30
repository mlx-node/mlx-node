namespace LegatoCore.Check;

/// <summary>The sentences of one request: those to check, and a few around them so that the model sees what they belong to.</summary>
public sealed record CheckWindow(IReadOnlyList<int> Places, IReadOnlyList<int> Asked)
{
    public const int MaxSentences = 40;
    public const int MaxCharacters = 4000;
    private const int Before = 2;
    private const int After = 1;

    /// <summary><paramref name="lengths"/> has the length of each sentence.</summary>
    public static List<CheckWindow> Windows(IReadOnlyList<int> missing, IReadOnlyList<int> lengths)
    {
        var windows = new List<CheckWindow>();
        var asked = new List<int>();
        var size = 0;

        void Close()
        {
            if (asked.Count == 0) return;
            var askedSet = new HashSet<int>(asked);
            var places = new List<int>();
            foreach (var place in asked)
            {
                var from = Math.Max(0, place - Before);
                var to = Math.Min(lengths.Count - 1, place + After);
                for (var near = from; near <= to; near++)
                {
                    var last = places.Count > 0 ? places[^1] : -1;
                    if (near > last && (askedSet.Contains(near) || lengths[near] <= MaxCharacters / 4))
                        places.Add(near);
                }
            }

            var askedNumbers = new List<int>();
            for (var i = 0; i < places.Count; i++)
            {
                if (askedSet.Contains(places[i])) askedNumbers.Add(i + 1);
            }
            windows.Add(new CheckWindow(places, askedNumbers));
            asked.Clear();
            size = 0;
        }

        foreach (var place in missing)
        {
            if (asked.Count > 0 && (asked.Count >= MaxSentences || size + lengths[place] > MaxCharacters))
                Close();
            asked.Add(place);
            size += lengths[place];
        }
        Close();
        return windows;
    }

    public bool Equals(CheckWindow? other)
    {
        if (ReferenceEquals(this, other)) return true;
        if (other is null) return false;
        return Places.SequenceEqual(other.Places) && Asked.SequenceEqual(other.Asked);
    }

    public override int GetHashCode() => HashCode.Combine(Places.Count, Asked.Count);
}
