using LegatoCore.Check;
using LegatoCore.Model;
using LegatoCore.Prompts;
using LegatoCore.Providers;
using LegatoCore.Remote;
using LegatoCore.Rewrite;
using LegatoCore.Store;

namespace LegatoCore.Engine;

/// <summary>The live engine of the app: local device pass first, then the picked local or cloud model.</summary>
public sealed class LiveWritingEngine : IWritingEngine
{
    private readonly record struct ModelNameEntry(string Name, string? Build = null);

    private sealed record Computer(PairedHost Host, RemoteHostEngine Connection, PortatoEngine Engine);

    private sealed record LocalSlot(PortatoEngine Engine, LocalTransport Transport, string Address);

    public SettingsStore Settings { get; }
    public ISecretVault Keys { get; }
    public IHostVault Vault { get; }
    public LocalPortato? LocalPortato { get; }

    private readonly object _lock = new();
    private readonly Dictionary<string, ModelNameEntry> _modelNames = new(StringComparer.Ordinal);
    private readonly Dictionary<string, ModelNameEntry> _answering = new(StringComparer.Ordinal);
    private readonly Checker _checker;
    private readonly Func<string, IModelTransport> _webFactory;
    private readonly Dictionary<string, IModelTransport> _transports = new(StringComparer.Ordinal);
    private readonly Dictionary<string, Computer> _computers = new(StringComparer.Ordinal);
    private readonly ThinkingMemory _thinking = new();
    private readonly ClaudeModel.Traits _claudeTraits = new();
    private LocalSlot? _local;

    public event Action? MetadataChanged;

    public LiveWritingEngine(
        SettingsStore settings,
        ISecretVault keys,
        IHostVault vault,
        LocalPortato? localPortato = null,
        ISpellChecker? spelling = null,
        Func<string, IModelTransport>? webFactory = null)
    {
        Settings = settings;
        Keys = keys;
        Vault = vault;
        LocalPortato = localPortato;
        _checker = new Checker(spelling ?? NoSpellChecker.Instance);
        _webFactory = webFactory ?? (addr => new WebTransport(addr));
    }

    public WritingProblem? Problem => ProblemOf(null);

    public WritingProblem? ProblemOf(EnginePick? pick)
    {
        var provider = pick?.Provider ?? Settings.Settings.Provider;
        if (provider is null) return WritingProblem.NotSetUp();

        if (provider == Provider.Portato)
        {
            var (local, paired) = ResolvePlace();
            if (local is not null) return local.Problem;
            if (paired is not null) return Vault.HasToken(paired.Id) ? null : WritingProblem.NotPaired(paired.Name);
            return WritingProblem.NotSetUp();
        }

        if (!Keys.HasKey(provider.Value)) return WritingProblem.NotSetUp();
        return Settings.Settings.HasConsent(provider.Value) ? null : WritingProblem.NeedsConsent(provider.Value);
    }

    private (LocalPortato? Local, PairedHost? Paired) ResolvePlace()
    {
        var id = Settings.Settings.HostId;
        var hosts = Vault.Hosts;
        if (LocalPortato is not null && (LocalPortato.IsLocalHostId(id) || (id is null && hosts.Count == 0)))
            return (LocalPortato, null);
        if (id is not null)
            return (null, hosts.FirstOrDefault(h => h.Id == id));
        return hosts.Count == 1 ? (null, hosts[0]) : (null, null);
    }

    public AnswerSource? SourceOf(EnginePick? pick = null, bool isCheck = false)
    {
        var provider = pick?.Provider ?? Settings.Settings.Provider;
        if (provider is null) return null;

        var choice = ChoiceFor(provider.Value, pick);
        var picked = isCheck ? choice.Check : choice.Rewrite;

        if (provider != Provider.Portato)
        {
            var id = picked ?? provider.Value.DefaultModel(isCheck ? PromptTask.Check : PromptTask.Rewrite) ?? "";
            ModelNameEntry? known;
            lock (_lock) known = _modelNames.TryGetValue(id, out var entry) ? entry : null;
            return new AnswerSource(provider.Value, known?.Name ?? provider.Value.PrettyName(id));
        }

        AnswerSource BuildPortatoSource(string hostKey, string? computer = null, bool byWayOfThisDevice = false)
        {
            ModelNameEntry? model;
            lock (_lock)
            {
                if (picked is not null)
                    model = _modelNames.TryGetValue(picked, out var e) ? e : new ModelNameEntry(picked);
                else
                    model = _answering.TryGetValue(hostKey, out var a) ? a : null;
            }
            return new AnswerSource(Provider.Portato, model?.Name, model?.Build, computer, byWayOfThisDevice);
        }

        var (local, paired) = ResolvePlace();
        if (paired is not null) return BuildPortatoSource(paired.Id, paired.Name);
        if (local is not null)
        {
            var remote = local.Status.RemoteName;
            return BuildPortatoSource(LocalPortato.HostId, remote, byWayOfThisDevice: remote is not null);
        }
        return null;
    }

    private ITextModel BuildModel(EnginePick? pick = null)
    {
        if (ProblemOf(pick) is { } problem) throw problem.ToException();
        var provider = pick?.Provider ?? Settings.Settings.Provider;
        if (provider is null) throw WritingProblem.NotSetUp().ToException();
        return BuildModelForProvider(provider.Value, ChoiceFor(provider.Value, pick), keyOverride: null);
    }

    private ModelChoice ChoiceFor(Provider provider, EnginePick? pick)
    {
        if (pick is null || (pick.Model is null && provider != Provider.Portato))
            return Settings.Settings.ChoiceFor(provider);
        return new ModelChoice(pick.Model, pick.Model);
    }

    private ITextModel BuildModelForProvider(Provider provider, ModelChoice choice, string? keyOverride)
    {
        if (provider == Provider.Portato) return BuildPortatoModel(choice);

        var key = keyOverride ?? Keys.ReadKey(provider);
        if (key is null) throw WritingProblem.NotSetUp().ToException();
        if (!WebProblem.IsUsable(key)) throw WritingProblem.WrongKey(provider).ToException();

        return provider switch
        {
            Provider.OpenAI => new OpenAIModel(key, choice, GetCloudTransport(OpenAIModel.Address, provider), _thinking),
            Provider.Gemini => new GeminiModel(key, choice, GetCloudTransport(GeminiModel.Address, provider), _thinking),
            _ => new ClaudeModel(key, choice, GetCloudTransport(ClaudeModel.Address, provider), _thinking, _claudeTraits)
        };
    }

    private PortatoModel BuildPortatoModel(ModelChoice choice)
    {
        var (local, paired) = ResolvePlace();
        if (paired is not null)
        {
            var computer = GetComputer(paired);
            return new PortatoModel(
                hostId: paired.Id,
                hostName: paired.Name,
                choice: choice,
                transport: new HostTransport(computer.Connection, paired.Name),
                engine: computer.Engine,
                memory: _thinking);
        }

        if (local is not null)
        {
            var endpoint = local.ReadEndpoint() ?? throw local.ClosedProblem.ToException();
            var (engine, transport) = GetLocalEngine(local, endpoint);
            return new PortatoModel(
                hostId: LocalPortato.HostId,
                hostName: endpoint.ProblemAppName,
                placeName: endpoint.ProblemPlaceName,
                choice: choice,
                transport: transport.Way(endpoint.RemoteName),
                engine: engine,
                memory: _thinking);
        }

        throw WritingProblem.NotSetUp().ToException();
    }

    private IModelTransport GetCloudTransport(string address, Provider company)
    {
        lock (_lock)
        {
            if (_transports.TryGetValue(address, out var known)) return known;
            var created = new ConsentTransport(_webFactory(address), company, Settings);
            _transports[address] = created;
            return created;
        }
    }

    private Computer GetComputer(PairedHost host)
    {
        lock (_lock)
        {
            if (_computers.TryGetValue(host.Id, out var known) && known.Host.PairedAt == host.PairedAt)
                return known;
            var created = new Computer(
                host,
                Vault.CreateEngine(host),
                new PortatoEngine(learned: facts => LearnFacts(facts, host.Id)));
            _computers[host.Id] = created;
            return created;
        }
    }

    private (PortatoEngine Engine, LocalTransport Transport) GetLocalEngine(
        LocalPortato portato,
        LocalPortato.EndpointInfo endpoint)
    {
        lock (_lock)
        {
            if (_local is { } slot && slot.Address == endpoint.Address)
                return (slot.Engine, slot.Transport);

            var transport = _local?.Transport ?? new LocalTransport(portato);
            var engine = new PortatoEngine(
                startModel: () => portato.ReadEndpoint()?.StartModel,
                learned: facts => LearnFacts(facts, LocalPortato.HostId));
            _answering.Remove(LocalPortato.HostId);
            _local = new LocalSlot(engine, transport, endpoint.Address);
            return (engine, transport);
        }
    }

    private void LearnFacts(PortatoEngine.Facts facts, string computerKey)
    {
        var changed = false;
        lock (_lock)
        {
            ModelNameEntry? answeringEntry = null;
            foreach (var row in facts.Rows)
            {
                var entry = new ModelNameEntry(row.Name, row.Build);
                if (!_modelNames.TryGetValue(row.Id, out var existing) || existing != entry)
                {
                    _modelNames[row.Id] = entry;
                    changed = true;
                }
                if (row.Id == facts.Answering) answeringEntry = entry;
            }

            if (answeringEntry.HasValue)
            {
                if (!_answering.TryGetValue(computerKey, out var prev) || prev != answeringEntry.Value)
                {
                    _answering[computerKey] = answeringEntry.Value;
                    changed = true;
                }
            }
            else if (_answering.Remove(computerKey))
            {
                changed = true;
            }
        }
        if (changed) MetadataChanged?.Invoke();
    }

    private void Remember(IEnumerable<ModelInfo> models)
    {
        var changed = false;
        lock (_lock)
        {
            foreach (var m in models)
            {
                var entry = new ModelNameEntry(m.Name, m.Build);
                if (!_modelNames.TryGetValue(m.Id, out var existing) || existing != entry)
                {
                    _modelNames[m.Id] = entry;
                    changed = true;
                }
            }
        }
        if (changed) MetadataChanged?.Invoke();
    }

    private void ReloadStores()
    {
        Settings.Reload();
        Keys.Reload();
        Vault.Reload();
    }

    public IAsyncEnumerable<CheckResult> CheckAsync(string text, CancellationToken cancellationToken = default)
    {
        ReloadStores();
        var current = Settings.Settings;
        ITextModel? model = null;
        WritingProblem? problem = null;
        try { model = BuildModel(); }
        catch (WritingProblemException ex) { problem = ex.Problem; }
        return _checker.CheckAsync(text, new CheckRules(current), current.Words, model, problem, cancellationToken);
    }

    public void Dismiss(Correction correction) => _checker.Dismiss(correction);

    public IAsyncEnumerable<string> RunAsync(
        WritingAction action,
        string text,
        IReadOnlyList<string>? earlier = null,
        RunOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ReloadStores();
        options ??= new RunOptions();
        ITextModel model;
        try { model = BuildModel(options.By); }
        catch (Exception ex) { return FailingStream(ex); }

        return Rewriter.RunAsync(action, text, earlier ?? [], Settings.Settings, model, options, cancellationToken: cancellationToken);
    }

    public void WarmUp()
    {
        ReloadStores();
        if (Settings.Settings.Provider != Provider.Portato || Problem is not null) return;

        var (local, paired) = ResolvePlace();
        if (local is not null)
        {
            var ep = local.ReadEndpoint();
            if (ep is null) return;
            var (engine, transport) = GetLocalEngine(local, ep);
            _ = Task.Run(async () => { try { await engine.GetFactsAsync(transport); } catch { } });
        }
        else if (paired is not null)
        {
            var computer = GetComputer(paired);
            var transport = new HostTransport(computer.Connection, paired.Name);
            _ = Task.Run(async () =>
            {
                try { _ = await computer.Connection.PingAsync(); } catch { return; }
                try { await computer.Engine.GetFactsAsync(transport); } catch { }
                try { await computer.Connection.WarmUpAsync(); } catch { }
            });
        }
    }

    public async Task<IReadOnlyList<ModelInfo>> ModelsOfAsync(Provider provider, CancellationToken cancellationToken = default)
    {
        var model = BuildModelForProvider(provider, Settings.Settings.ChoiceFor(provider), keyOverride: null);
        var models = await model.ModelsAsync(cancellationToken);
        Remember(models);
        return models;
    }

    public async Task TestKeyAsync(string key, Provider provider, CancellationToken cancellationToken = default)
    {
        if (!provider.NeedsKey()) throw WritingProblem.NotSetUp().ToException();
        var trimmed = key.Trim();
        var model = BuildModelForProvider(provider, new ModelChoice(), keyOverride: trimmed);
        _ = await model.ModelsAsync(cancellationToken);
    }

    private static async IAsyncEnumerable<string> FailingStream(Exception error)
    {
        await Task.CompletedTask;
        throw error;
#pragma warning disable CS0162
        yield break;
#pragma warning restore CS0162
    }
}
