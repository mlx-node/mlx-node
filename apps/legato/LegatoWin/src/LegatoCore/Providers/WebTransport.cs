using System.Net.Http.Headers;
using System.Runtime.CompilerServices;
using System.Text;
using LegatoCore.Model;

namespace LegatoCore.Providers;

/// <summary>
/// The API of a company over the internet, or a local engine. Keeps no cookies, no cache, follows no redirects.
/// </summary>
public sealed class WebTransport : IModelTransport, IDisposable
{
    private readonly string _base;
    private readonly HttpClient _client;
    private readonly TimeSpan _longest;

    public WebTransport(string baseAddress, bool bypassProxy = false, TimeSpan? longest = null)
    {
        _base = baseAddress.TrimEnd('/');
        _longest = longest ?? TimeSpan.FromSeconds(300);

        var handler = new SocketsHttpHandler
        {
            UseCookies = false,
            AllowAutoRedirect = false,
            UseProxy = !bypassProxy,
            PooledConnectionLifetime = TimeSpan.FromMinutes(2),
            ConnectTimeout = TimeSpan.FromSeconds(15)
        };
        _client = new HttpClient(handler, disposeHandler: true)
        {
            Timeout = Timeout.InfiniteTimeSpan
        };
    }

    /// <summary>Local Portato engine: bypasses system proxies so no proxy sees its token, and allows 3600s for large models.</summary>
    public static WebTransport ForLocalDevice(string address) =>
        new(address, bypassProxy: true, longest: TimeSpan.FromSeconds(3600));

    public void Dispose() => _client.Dispose();

    public async Task<ModelReply> SendAsync(ModelRequest request, CancellationToken cancellationToken = default)
    {
        if (!Uri.TryCreate(_base + request.Path, UriKind.Absolute, out var uri))
            throw WritingProblem.Other("The address is wrong.").ToException();

        using var httpReq = new HttpRequestMessage(new HttpMethod(request.Method), uri);
        foreach (var (name, value) in request.Headers)
            httpReq.Headers.TryAddWithoutValidation(name, value);

        if (request.Body is not null)
        {
            var payload = Asking.SerializeSortedUtf8(request.Body);
            httpReq.Content = new ByteArrayContent(payload);
            httpReq.Content.Headers.ContentType = new MediaTypeHeaderValue("application/json");
        }

        using var firstByteCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        firstByteCts.CancelAfter(request.Limit);

        HttpResponseMessage response;
        try
        {
            response = await _client.SendAsync(httpReq, HttpCompletionOption.ResponseHeadersRead, firstByteCts.Token);
        }
        catch (Exception ex)
        {
            throw MapError(ex, cancellationToken, firstByteCts.IsCancellationRequested);
        }

        var headers = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var h in response.Headers)
            headers[h.Key.ToLowerInvariant()] = string.Join(", ", h.Value);
        foreach (var h in response.Content.Headers)
            headers[h.Key.ToLowerInvariant()] = string.Join(", ", h.Value);

        return new ModelReply(
            (int)response.StatusCode,
            headers,
            ReadPiecesAsync(response, request.Limit, _longest, cancellationToken));
    }

    private static async IAsyncEnumerable<byte[]> ReadPiecesAsync(
        HttpResponseMessage response,
        TimeSpan chunkLimit,
        TimeSpan totalLimit,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        using var ownedResponse = response;
        using var totalCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        totalCts.CancelAfter(totalLimit);

        await using var stream = await ownedResponse.Content.ReadAsStreamAsync(totalCts.Token);
        var buffer = new byte[16 * 1024];

        while (true)
        {
            using var chunkCts = CancellationTokenSource.CreateLinkedTokenSource(totalCts.Token);
            chunkCts.CancelAfter(chunkLimit);

            int read;
            try
            {
                read = await stream.ReadAsync(buffer, chunkCts.Token);
            }
            catch (Exception ex)
            {
                throw MapError(ex, cancellationToken, chunkCts.IsCancellationRequested || totalCts.IsCancellationRequested);
            }

            if (read == 0) break;
            var slice = new byte[read];
            Buffer.BlockCopy(buffer, 0, slice, 0, read);
            yield return slice;
        }
    }

    private static Exception MapError(Exception ex, CancellationToken callerToken, bool timedOut)
    {
        if (callerToken.IsCancellationRequested) return new OperationCanceledException(callerToken);
        if (ex is WritingProblemException) return ex;
        if (timedOut || ex is TaskCanceledException or TimeoutException) return WritingProblem.Timeout().ToException();
        return WritingProblem.Offline().ToException();
    }
}

/// <summary>What the providers have in common in their error answers.</summary>
public static class WebProblem
{
    public static TimeSpan? RetryAfter(IReadOnlyDictionary<string, string> headers)
    {
        if (headers.TryGetValue("retry-after-ms", out var msText)
            && double.TryParse(msText, System.Globalization.CultureInfo.InvariantCulture, out var ms)
            && ms is >= 0 and <= 86_400_000)
        {
            return TimeSpan.FromMilliseconds((int)ms);
        }

        if (headers.TryGetValue("retry-after", out var secText)
            && double.TryParse(secText, System.Globalization.CultureInfo.InvariantCulture, out var sec)
            && sec is >= 0 and <= 86_400)
        {
            return TimeSpan.FromMilliseconds((int)(sec * 1000));
        }
        return null;
    }

    /// <summary>A key that no HTTP header can carry is a wrong key.</summary>
    public static bool IsUsable(string? key)
    {
        if (string.IsNullOrEmpty(key)) return false;
        foreach (var b in Encoding.UTF8.GetBytes(key))
        {
            if (b is < 0x21 or > 0x7E) return false;
        }
        return true;
    }
}
