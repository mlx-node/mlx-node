using LegatoCore.Engine;
using LegatoCore.Model;

namespace LegatoCore.Shared;

public enum ActionRunPhaseKind
{
    Idle,
    Working,
    Done,
    Stopped,
    Failed
}

public sealed record ActionRunPhase(ActionRunPhaseKind Kind, WritingProblem? Problem = null)
{
    public static ActionRunPhase Idle { get; } = new(ActionRunPhaseKind.Idle);
    public static ActionRunPhase Working { get; } = new(ActionRunPhaseKind.Working);
    public static ActionRunPhase Done { get; } = new(ActionRunPhaseKind.Done);
    public static ActionRunPhase Stopped { get; } = new(ActionRunPhaseKind.Stopped);
    public static ActionRunPhase Failed(WritingProblem problem) => new(ActionRunPhaseKind.Failed, problem);
}

/// <summary>One action on one text: the answer while it streams, and the ones that the person did not take.</summary>
public sealed class ActionRun : IDisposable
{
    private readonly IWritingEngine _engine;
    private readonly List<string> _earlier = [];
    private RunOptions _options = new();
    private CancellationTokenSource? _cts;

    public WritingAction? Action { get; private set; }
    public string Source { get; private set; } = "";
    public string Answer { get; private set; } = "";
    public IReadOnlyList<DiffPiece> Changes { get; private set; } = [];
    public ActionRunPhase Phase { get; private set; } = ActionRunPhase.Idle;

    public bool IsWorking => Phase.Kind == ActionRunPhaseKind.Working;
    public WritingProblem? Problem => Phase.Kind == ActionRunPhaseKind.Failed ? Phase.Problem : null;

    public event Action? StateChanged;

    public ActionRun(IWritingEngine engine) => _engine = engine;

    public void Dispose() => Stop();

    public Task StartAsync(WritingAction action, string text, RunOptions? options = null)
    {
        Action = action;
        _options = options ?? new RunOptions();
        Source = text;
        _earlier.Clear();
        return BeginAsync();
    }

    /// <summary>Another answer for the same text.</summary>
    public Task AgainAsync()
    {
        if (Phase.Kind == ActionRunPhaseKind.Done) _earlier.Add(Answer);
        return BeginAsync();
    }

    public void Stop()
    {
        _cts?.Cancel();
        _cts?.Dispose();
        _cts = null;
        if (Phase.Kind == ActionRunPhaseKind.Working)
        {
            Phase = string.IsNullOrEmpty(Answer) ? ActionRunPhase.Idle : ActionRunPhase.Stopped;
            StateChanged?.Invoke();
        }
    }

    public void Clear()
    {
        Stop();
        Action = null;
        Source = "";
        Answer = "";
        Changes = [];
        Phase = ActionRunPhase.Idle;
        StateChanged?.Invoke();
    }

    private async Task BeginAsync()
    {
        if (Action is not { } action) return;
        _cts?.Cancel();
        _cts?.Dispose();
        _cts = new CancellationTokenSource();
        var ct = _cts.Token;

        Answer = "";
        Changes = [];
        Phase = ActionRunPhase.Working;
        StateChanged?.Invoke();

        var earlierSnapshot = _earlier.ToArray();
        try
        {
            await foreach (var text in _engine.RunAsync(action, Source, earlierSnapshot, _options, ct))
            {
                if (ct.IsCancellationRequested) return;
                Answer = text;
                StateChanged?.Invoke();
            }
            if (ct.IsCancellationRequested) return;
            Finish();
        }
        catch (OperationCanceledException)
        {
            // Stopped or superseded
        }
        catch (Exception ex)
        {
            if (ct.IsCancellationRequested) return;
            Phase = ActionRunPhase.Failed(WritingProblem.FromException(ex));
            StateChanged?.Invoke();
        }
    }

    private void Finish()
    {
        if (string.IsNullOrEmpty(Answer))
        {
            Phase = ActionRunPhase.Failed(WritingProblem.BadAnswer());
        }
        else
        {
            if (Action?.Result == ActionResult.Replace && Action.Builtin != ActionBuiltin.Translate)
                Changes = DiffPiece.Changes(Source, Answer);
            Phase = ActionRunPhase.Done;
        }
        StateChanged?.Invoke();
    }
}
