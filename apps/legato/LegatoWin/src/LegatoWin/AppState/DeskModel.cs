using LegatoCore.Engine;
using LegatoCore.Model;
using LegatoCore.Providers;
using LegatoCore.Remote;
using LegatoCore.Shared;
using LegatoCore.Store;
using LegatoDesk;

namespace LegatoWin.AppState;

/// <summary>Shared application model passed to Pill, Panel, Settings, Setup, and Pairing views.</summary>
public sealed class DeskModel
{
    public const int MostCompared = 3;

    public SettingsStore Store { get; }
    public ISecretVault Keys { get; }
    public IHostVault Vault { get; }
    public IWritingEngine Engine { get; }
    public DeskParts Desk { get; }
    public ActionDraft Draft { get; } = new();
    public bool HasUpdater { get; init; } = false;

    private SettingsPage _settingsPage = SettingsPage.Model;
    private bool _isRecordingShortcut;
    private DeskText? _ownSelection;
    private Dictionary<ShortcutName, ShortcutProblem> _shortcutProblems = new();
    private UpdateState _updateState = UpdateState.None;

    public event Action? StateChanged;
    public event Action<SettingsPage?>? ShowSettingsRequested;
    public event Action? ShowSetupRequested;
    public event Action<DeskText?>? OwnSelectionChanged;
    public event Action? ScreenCaptureRequested;
    public event Action? CheckUpdatesRequested;

    public DeskModel(
        SettingsStore store,
        ISecretVault keys,
        IHostVault vault,
        IWritingEngine engine,
        DeskParts desk)
    {
        Store = store;
        Keys = keys;
        Vault = vault;
        Engine = engine;
        Desk = desk;
        Store.Changed += _ => StateChanged?.Invoke();
        Vault.Changed += () => StateChanged?.Invoke();
    }

    public WritingSettings Settings
    {
        get => Store.Settings;
        set => Store.Settings = value;
    }

    public SettingsPage SettingsPage
    {
        get => _settingsPage;
        set
        {
            if (_settingsPage == value) return;
            _settingsPage = value;
            StateChanged?.Invoke();
        }
    }

    public bool IsRecordingShortcut
    {
        get => _isRecordingShortcut;
        set
        {
            if (_isRecordingShortcut == value) return;
            _isRecordingShortcut = value;
            Desk.Shortcuts.Suppress(value);
            StateChanged?.Invoke();
        }
    }

    public DeskText? OwnSelection
    {
        get => _ownSelection;
        set
        {
            _ownSelection = value;
            OwnSelectionChanged?.Invoke(value);
        }
    }

    public IReadOnlyDictionary<ShortcutName, ShortcutProblem> ShortcutProblems => _shortcutProblems;

    public void SetShortcutProblems(Dictionary<ShortcutName, ShortcutProblem> problems)
    {
        _shortcutProblems = problems;
        StateChanged?.Invoke();
    }

    public UpdateState UpdateState
    {
        get => _updateState;
        set
        {
            if (_updateState == value) return;
            _updateState = value;
            StateChanged?.Invoke();
        }
    }

    public void ShowSettings(SettingsPage? page = null)
    {
        if (page is { } p) SettingsPage = p;
        ShowSettingsRequested?.Invoke(page);
    }

    public void ShowSetup() => ShowSetupRequested?.Invoke();
    public void RequestScreenCapture() => ScreenCaptureRequested?.Invoke();
    public void RequestCheckUpdates() => CheckUpdatesRequested?.Invoke();

    public PortatoWatch CreatePortatoWatch() => new(Desk.Portato);

    public ModelSource? Source => Settings.Source(Vault.Hosts.Select(h => h.Id).ToArray());

    public void Pick(ModelSource source)
    {
        Store.Update(s => TidyCompare(s.Pick(source)));
    }

    public bool IsAllowed(Provider provider) =>
        !provider.NeedsKey() || Settings.Consents.ContainsKey(provider.ToRawValue());

    public void Allow(Provider provider, bool allowed = true)
    {
        Store.Update(s =>
        {
            var consents = new Dictionary<string, DateTimeOffset>(s.Consents);
            if (allowed) consents[provider.ToRawValue()] = DateTimeOffset.UtcNow;
            else consents.Remove(provider.ToRawValue());
            return s with { Consents = consents };
        });
    }

    public void RemoveKey(Provider provider)
    {
        Keys.RemoveKey(provider);
        Allow(provider, false);
        StateChanged?.Invoke();
    }

    public void Paired(PairedHost host) => Pick(ModelSource.Paired(host.Id));

    public void Forget(PairedHost host)
    {
        var secrets = Vault.ReadSecrets(host.Id);
        if (secrets is not null)
        {
            var remote = new RemoteHostEngine(host, () => secrets, () => Vault.DeviceName, Vault.DeviceId);
            _ = Task.Run(async () =>
            {
                try { await remote.SendAndDrainAsync("DELETE", "/remote/pair", null, TimeSpan.FromSeconds(5), CancellationToken.None); }
                catch { }
            });
        }
        Vault.Forget(host.Id);
        if (Settings.HostId == host.Id)
            Store.Update(s => s.UseHost(LocalPortato.HostId));
        StateChanged?.Invoke();
    }

    public void SetModel(string? modelId, bool isCheck, Provider provider)
    {
        Store.Update(s =>
        {
            var current = s.ChoiceFor(provider);
            var updated = isCheck ? current with { Check = modelId } : current with { Rewrite = modelId };
            var models = new Dictionary<string, ModelChoice>(s.Models)
            {
                [provider.ToRawValue()] = updated
            };
            return TidyCompare(s with { Models = models });
        });
    }

    public WritingProblem? ProblemOf(EnginePick? pick, PortatoWatch portato)
    {
        _ = portato.Status;
        return Engine.ProblemOf(pick);
    }

    public bool IsModelReady(PortatoWatch portato) => ProblemOf(null, portato) is null;

    public bool IsFirst(EnginePick pick)
    {
        if (pick.Provider == Provider.Portato) return Settings.Provider == Provider.Portato;
        return pick.Provider == Settings.Provider && Engine.SourceOf(pick) == Engine.SourceOf(null);
    }

    public void CompareWith(EnginePick pick)
    {
        if (Settings.Desk.ComparesWith.Count >= MostCompared || Settings.Desk.ComparesWith.Contains(pick) || IsFirst(pick))
            return;
        Store.Update(s => s with
        {
            Desk = s.Desk with { ComparesWith = [.. s.Desk.ComparesWith, pick] }
        });
    }

    public void RemoveCompare(EnginePick pick)
    {
        Store.Update(s => s with
        {
            Desk = s.Desk with { ComparesWith = s.Desk.ComparesWith.Where(p => p != pick).ToList() }
        });
    }

    private WritingSettings TidyCompare(WritingSettings settings)
    {
        var picks = settings.Desk.ComparesWith.Where(p =>
        {
            if (p.Provider == Provider.Portato) return settings.Provider != Provider.Portato;
            return !(p.Provider == settings.Provider && Engine.SourceOf(p) == Engine.SourceOf(null));
        }).ToList();
        return picks.SequenceEqual(settings.Desk.ComparesWith)
            ? settings
            : settings with { Desk = settings.Desk with { ComparesWith = picks } };
    }
}
