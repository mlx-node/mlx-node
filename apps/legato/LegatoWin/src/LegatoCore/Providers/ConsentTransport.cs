using LegatoCore.Model;
using LegatoCore.Store;

namespace LegatoCore.Providers;

/// <summary>
/// Re-checks persisted consent before every POST so revoking consent takes effect immediately even mid-document.
/// </summary>
public sealed class ConsentTransport : IModelTransport
{
    private readonly IModelTransport _web;
    private readonly Provider _company;
    private readonly SettingsStore _settings;

    public ConsentTransport(IModelTransport web, Provider company, SettingsStore settings)
    {
        _web = web;
        _company = company;
        _settings = settings;
    }

    public async Task<ModelReply> SendAsync(ModelRequest request, CancellationToken cancellationToken = default)
    {
        // GET /models has no user text in it.
        if (string.Equals(request.Method, "POST", StringComparison.OrdinalIgnoreCase))
        {
            _settings.Reload();
            if (!_settings.Settings.HasConsent(_company))
                throw WritingProblem.NeedsConsent(_company).ToException();
        }
        return await _web.SendAsync(request, cancellationToken);
    }

    public Exception Told(Exception error) => _web.Told(error);
}
