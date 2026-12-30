namespace LegatoCore.Shared;

/// <summary>
/// Prevents stale async capture reads from superseding a newer invocation of Legato.
/// </summary>
public sealed class LatestWay
{
    private int _turn;

    /// <summary>The person takes another way.</summary>
    public void Begin() => Interlocked.Increment(ref _turn);

    /// <summary><paramref name="show"/> gets what <paramref name="read"/> brings, if no newer way began meanwhile.</summary>
    public async Task OpenAsync<T>(Func<Task<T>> read, Action<T> show)
    {
        var mine = Interlocked.Increment(ref _turn);
        var text = await read();
        if (Volatile.Read(ref _turn) == mine) show(text);
    }
}
