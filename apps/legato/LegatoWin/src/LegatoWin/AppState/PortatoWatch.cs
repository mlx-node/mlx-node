using LegatoCore.Model;
using LegatoDesk;

namespace LegatoWin.AppState;

/// <summary>Live status watcher for Portato on this PC, active only while a page or panel observes it.</summary>
public sealed class PortatoWatch
{
    public static readonly Uri Website = new("https://portato.si");

    private readonly Func<PortatoStatus> _probe;
    private readonly Func<bool, bool> _openAction;
    private DateTimeOffset? _openingUntil;

    public PortatoStatus Status { get; private set; }
    public bool IsOpening { get; private set; }

    public event Action? Changed;

    public PortatoWatch(IPortatoLauncher launcher)
        : this(() => launcher.GetStatus(), activate => launcher.Launch(activate))
    {
    }

    public PortatoWatch(Func<PortatoStatus> probe, Func<bool, bool>? openAction = null, bool isOpening = false)
    {
        _probe = probe;
        _openAction = openAction ?? (_ => false);
        IsOpening = isOpening;
        Status = _probe();
    }

    public bool IsReady => Status.State == PortatoState.Ready;

    public (string Text, Tone Tone) Badge
    {
        get
        {
            if (IsOpening) return ("Starting", Tone.Warning);
            return Status.State switch
            {
                PortatoState.Missing => ("Not installed", Tone.Neutral),
                PortatoState.Closed => ("Not open", Tone.Neutral),
                PortatoState.EngineOff => ("Engine is off", Tone.Warning),
                PortatoState.Ready => ("Ready", Tone.Success),
                _ => ("Not open", Tone.Neutral)
            };
        }
    }

    public string Detail
    {
        get
        {
            if (IsOpening) return "The engine starts. This can take a minute.";
            return Status.State switch
            {
                PortatoState.Missing => "Portato is a free app that runs models on your own PC.",
                PortatoState.Closed => "Free and private. Nothing leaves this PC.",
                PortatoState.EngineOff => "Portato is open. Start its engine there.",
                PortatoState.Ready when string.IsNullOrEmpty(Status.RemoteName) => "Free and private. Nothing leaves this PC.",
                PortatoState.Ready => $"Portato here uses the engine of {Status.RemoteName}, so your texts go there.",
                _ => "Free and private. Nothing leaves this PC."
            };
        }
    }

    public void Refresh()
    {
        var next = _probe();
        var wasOpening = IsOpening;
        if (IsOpening && (next.State == PortatoState.Ready || (_openingUntil is not null && DateTimeOffset.UtcNow > _openingUntil)))
            IsOpening = false;

        if (!Equals(next, Status) || wasOpening != IsOpening)
        {
            Status = next;
            Changed?.Invoke();
        }
    }

    public async Task FollowAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            Refresh();
            try { await Task.Delay(TimeSpan.FromSeconds(1), ct); }
            catch (OperationCanceledException) { break; }
        }
    }

    public void Open()
    {
        var isRunning = Status.State == PortatoState.EngineOff;
        IsOpening = !isRunning;
        _openingUntil = DateTimeOffset.UtcNow.AddSeconds(60);
        _openAction(isRunning);
        Changed?.Invoke();
    }
}
