using LegatoCore.Model;
using LegatoCore.Providers;

namespace LegatoCore.Shared;

public enum ModelSourceKind
{
    ThisDevice,
    Paired,
    Company
}

/// <summary>Where the model of the person runs.</summary>
public sealed record ModelSource(ModelSourceKind Kind, string? HostId = null, Provider? CompanyProvider = null)
{
    public static ModelSource ThisDevice() => new(ModelSourceKind.ThisDevice);
    public static ModelSource Paired(string hostId) => new(ModelSourceKind.Paired, HostId: hostId);
    public static ModelSource Company(Provider provider) => new(ModelSourceKind.Company, CompanyProvider: provider);
}

public static class ModelSourceExtensions
{
    /// <summary>The source that the engine uses, by its rule. <paramref name="hosts"/> are the ids of the paired computers.</summary>
    public static ModelSource? Source(this WritingSettings settings, IReadOnlyList<string> hosts)
    {
        if (settings.Provider is not { } provider) return null;
        if (provider != Provider.Portato) return ModelSource.Company(provider);
        if (settings.HostId is null)
            return hosts.Count == 0 ? ModelSource.ThisDevice() : hosts.Count == 1 ? ModelSource.Paired(hosts[0]) : null;
        if (LocalPortato.IsLocalHostId(settings.HostId)) return ModelSource.ThisDevice();
        return hosts.Contains(settings.HostId, StringComparer.Ordinal) ? ModelSource.Paired(settings.HostId) : null;
    }

    public static WritingSettings Pick(this WritingSettings settings, ModelSource source)
    {
        switch (source.Kind)
        {
            case ModelSourceKind.Company:
                return settings with { Provider = source.CompanyProvider };
            case ModelSourceKind.ThisDevice:
                settings = settings.UseHost(LocalPortato.HostId);
                break;
            case ModelSourceKind.Paired:
                settings = settings.UseHost(source.HostId);
                break;
        }
        var comparesWith = settings.Desk.ComparesWith.Where(p => p.Provider != Provider.Portato).ToList();
        return settings with
        {
            Provider = Provider.Portato,
            Desk = settings.Desk with { ComparesWith = comparesWith }
        };
    }

    public static WritingSettings UseHost(this WritingSettings settings, string? hostId)
    {
        if (settings.HostId == hostId) return settings;
        var models = new Dictionary<string, ModelChoice>(settings.Models);
        models.Remove(Provider.Portato.ToRawValue());
        return settings with { Models = models, HostId = hostId };
    }
}
