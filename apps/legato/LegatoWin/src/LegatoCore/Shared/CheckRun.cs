using LegatoCore.Engine;
using LegatoCore.Model;

namespace LegatoCore.Shared;

/// <summary>The corrections of one text that does not change, as in panels on selected text.</summary>
public sealed class CheckRun : IDisposable
{
    private readonly IWritingEngine _engine;
    private CancellationTokenSource? _cts;

    public string Source { get; private set; } = "";
    public IReadOnlyList<Correction> Corrections { get; private set; } = [];
    public bool IsWorking { get; private set; }
    public bool IsComplete { get; private set; }
    public WritingProblem? Problem { get; private set; }

    public event Action? StateChanged;

    public CheckRun(IWritingEngine engine) => _engine = engine;

    public void Dispose() => Stop();

    /// <summary>The text with all remaining corrections applied.</summary>
    public string Corrected => TextFixes.Apply(Corrections.SelectMany(c => c.Edits), Source) ?? Source;

    public IReadOnlyList<DiffPiece> Changes =>
        TextFixes.Pieces(Source, new TextRange(0, Source.Length), Corrections.SelectMany(c => c.Edits));

    public async Task StartAsync(string text)
    {
        _cts?.Cancel();
        _cts?.Dispose();
        _cts = new CancellationTokenSource();
        var ct = _cts.Token;

        Source = text;
        Corrections = [];
        IsWorking = true;
        IsComplete = false;
        Problem = null;
        StateChanged?.Invoke();

        try
        {
            await foreach (var result in _engine.CheckAsync(text, ct))
            {
                if (ct.IsCancellationRequested) return;
                Corrections = result.Corrections;
                IsComplete = result.IsComplete;
                StateChanged?.Invoke();
            }
        }
        catch (OperationCanceledException)
        {
            return;
        }
        catch (Exception ex)
        {
            if (ct.IsCancellationRequested) return;
            Problem = WritingProblem.FromException(ex);
        }

        if (ct.IsCancellationRequested) return;
        IsWorking = false;
        StateChanged?.Invoke();
    }

    public void Skip(Correction correction)
    {
        _engine.Dismiss(correction);
        Corrections = Corrections.Where(c => !(c.Id == correction.Id && c.Range == correction.Range)).ToArray();
        StateChanged?.Invoke();
    }

    public void Stop()
    {
        _cts?.Cancel();
        _cts?.Dispose();
        _cts = null;
        if (IsWorking)
        {
            IsWorking = false;
            StateChanged?.Invoke();
        }
    }
}
