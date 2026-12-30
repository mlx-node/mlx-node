namespace LegatoCore.Shared;

public enum UpdateStateKind
{
    None,
    Found,
    Ready
}

/// <summary>What Legato knows about a newer version of itself.</summary>
public sealed record UpdateState(UpdateStateKind Kind, string? Version = null)
{
    public static UpdateState None { get; } = new(UpdateStateKind.None);
    public static UpdateState Found(string version) => new(UpdateStateKind.Found, version);
    public static UpdateState Ready(string version) => new(UpdateStateKind.Ready, version);

    public string MenuTitle => Kind switch
    {
        UpdateStateKind.None => "Check for Updates…",
        UpdateStateKind.Found => $"Update to Legato {Version}…",
        UpdateStateKind.Ready => $"Install Legato {Version}…",
        _ => "Check for Updates…"
    };

    public string Title => Kind switch
    {
        UpdateStateKind.None => "Look for a new version",
        UpdateStateKind.Found => $"Legato {Version} is out",
        UpdateStateKind.Ready => $"Legato {Version} is ready",
        _ => "Look for a new version"
    };

    public string? Detail => Kind == UpdateStateKind.Ready ? "It is installed when you quit Legato." : null;

    public string Button => Kind switch
    {
        UpdateStateKind.None => "Check now",
        UpdateStateKind.Found => "Show it",
        UpdateStateKind.Ready => "Install now",
        _ => "Check now"
    };
}
