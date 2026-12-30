using System.Buffers.Binary;
using System.Diagnostics;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using LegatoCore.Model;
using LegatoCore.Providers;
using LegatoCore.Remote;
using LegatoCore.Shared;
using Xunit;

namespace LegatoWinTests;

public sealed class ProvidersAndRemoteTests
{
    // -----------------------------------------------------------------------
    // ServerEventParser
    // -----------------------------------------------------------------------

    [Theory]
    [InlineData(1, "\n")]
    [InlineData(2, "\n")]
    [InlineData(3, "\n")]
    [InlineData(5, "\n")]
    [InlineData(1000, "\n")]
    [InlineData(1, "\r\n")]
    [InlineData(2, "\r\n")]
    [InlineData(3, "\r\n")]
    [InlineData(1000, "\r\n")]
    [InlineData(1, "\r")]
    [InlineData(3, "\r")]
    [InlineData(1000, "\r")]
    public void ServerEventParserReadsAnyChunkSizeLineEndingBomAndMultiLineData(int chunkSize, string newline)
    {
        var lines = new[]
        {
            "\uFEFF: hello comment",
            "event: one",
            "data: {\"a\":",
            "data:\"é 你\"}",
            "id: 7",
            "",
            "",
            "data: [DONE]",
            "",
            ""
        };
        var bytes = Encoding.UTF8.GetBytes(string.Join(newline, lines));
        var parser = new ServerEventParser();
        var events = new List<ServerEvent>();

        for (var i = 0; i < bytes.Length; i += chunkSize)
        {
            var len = Math.Min(chunkSize, bytes.Length - i);
            events.AddRange(parser.Feed(bytes.AsSpan(i, len)));
        }

        Assert.Equal(
            [
                new ServerEvent("one", "{\"a\":\n\"é 你\"}"),
                new ServerEvent("", "[DONE]")
            ],
            events);
    }

    [Fact]
    public void ServerEventParserDoesNotEmitWithoutBlankLine()
    {
        var parser = new ServerEventParser();
        Assert.Empty(parser.Feed(Encoding.UTF8.GetBytes("data: half\n")));
    }

    // -----------------------------------------------------------------------
    // CompanyFacts
    // -----------------------------------------------------------------------

    [Fact]
    public void CompanyFactsKeyHintsAndCanBeKeyValidatePrefixesAndCrossProviders()
    {
        // Empty returns no hint but cannot be a key
        Assert.Null(Provider.Claude.KeyHint(""));
        Assert.False(Provider.Claude.CanBeKey(""));

        // Whitespace rejected
        Assert.Equal("A key has no space in it.", Provider.Claude.KeyHint("sk-ant-123 456"));
        Assert.False(Provider.OpenAI.CanBeKey("sk-1234567890 1234567890"));

        // Cross-provider detection
        Assert.Equal("This looks like a key of Claude.", Provider.OpenAI.KeyHint("sk-ant-api03-abcdefghijkl"));
        Assert.Equal("This looks like a key of OpenAI.", Provider.Claude.KeyHint("sk-proj-1234567890abcdef"));
        Assert.Equal("This looks like a key of Gemini.", Provider.Claude.KeyHint("AIzaSyD1234567890abcdefg"));
        Assert.Equal("This looks like a key of Claude.", Provider.Gemini.KeyHint("sk-ant-1234567890abcdefg"));

        // Partial prefix while typing is allowed
        Assert.Null(Provider.Claude.KeyHint("sk-a"));
        Assert.Null(Provider.OpenAI.KeyHint("sk"));
        Assert.Equal("A key of Claude starts with sk-ant-.", Provider.Claude.KeyHint("xyz-1234"));
        Assert.Equal("A key of OpenAI starts with sk-.", Provider.OpenAI.KeyHint("xyz-1234"));

        // CanBeKey requires >= 20 chars and null hint
        Assert.False(Provider.Claude.CanBeKey("sk-ant-short"));
        Assert.True(Provider.Claude.CanBeKey("sk-ant-api03-1234567890"));
        Assert.True(Provider.OpenAI.CanBeKey("sk-proj-1234567890123456"));
        Assert.True(Provider.Gemini.CanBeKey("AIzaSyA1234567890123456"));

        // Metadata pages and descriptions
        Assert.Null(Provider.Portato.KeyPage());
        Assert.Null(Provider.Portato.PolicyPage());
        Assert.NotNull(Provider.Claude.KeyPage());
        Assert.NotNull(Provider.OpenAI.KeyPage());
        Assert.NotNull(Provider.Gemini.KeyPage());
        Assert.NotNull(Provider.Claude.PolicyPage());
        Assert.NotNull(Provider.OpenAI.PolicyPage());
        Assert.NotNull(Provider.Gemini.PolicyPage());
        Assert.Contains("Anthropic", Provider.Claude.KeptWords());
        Assert.Contains("years", Provider.Claude.KeptWords());
        Assert.DoesNotContain("years", Provider.OpenAI.KeptWords());
        Assert.NotNull(Provider.Gemini.FreeKeyWords());
        Assert.Null(Provider.Claude.FreeKeyWords());
        Assert.Null(Provider.OpenAI.FreeKeyWords());
    }

    // -----------------------------------------------------------------------
    // PairingCode
    // -----------------------------------------------------------------------

    private static string EncodePairingCodeJson(JsonObject obj) =>
        PairingCode.Prefix + HostProof.EncodeBase64Url(Encoding.UTF8.GetBytes(obj.ToJsonString()));

    private static JsonObject ValidPairingPayload(bool withRelay = false)
    {
        var fp = new string('a', 64);
        var hostId = "0123456789abcdef0123456789abcdef";
        var obj = new JsonObject
        {
            ["version"] = 1,
            ["hostId"] = hostId,
            ["hostName"] = "Studio Mac",
            ["addresses"] = new JsonArray("192.168.1.42", "fe80::1"),
            ["port"] = 8443,
            ["certFingerprint256"] = string.Join(':', Enumerable.Range(0, 32).Select(i => fp.Substring(i * 2, 2))),
            ["shortCode"] = "ab12-cd34",
            ["pin"] = "123456",
            ["scope"] = "inference",
            ["expiresAt"] = DateTimeOffset.UtcNow.AddMinutes(5).ToUnixTimeMilliseconds()
        };
        if (withRelay)
        {
            obj["relay"] = new JsonObject
            {
                ["url"] = "https://portato-relay.example-acct.workers.dev/",
                ["accessKey"] = new string('K', 43)
            };
        }
        return obj;
    }

    [Fact]
    public void PairingCodeParsesValidDirectAndRelayPayloads()
    {
        var raw = "  " + EncodePairingCodeJson(ValidPairingPayload(withRelay: true)) + "  ";
        var parsed = PairingCode.TryParse(raw);

        Assert.NotNull(parsed);
        Assert.Equal("0123456789abcdef0123456789abcdef", parsed!.HostId);
        Assert.Equal("Studio Mac", parsed.HostName);
        Assert.Equal(["192.168.1.42", "fe80::1"], parsed.Addresses);
        Assert.Equal(8443, parsed.Port);
        Assert.Equal(new string('A', 64), parsed.Fingerprint);
        Assert.Equal("AB12-CD34", parsed.ShortCode);
        Assert.Equal("123456", parsed.Pin);
        Assert.Equal(RemoteScope.Inference, parsed.Scope);
        Assert.NotNull(parsed.Relay);
        Assert.Equal("https://portato-relay.example-acct.workers.dev", parsed.Relay!.Url);
        Assert.Equal(new string('K', 43), parsed.Relay.AccessKey);

        var direct = PairingCode.TryParse(EncodePairingCodeJson(ValidPairingPayload(withRelay: false)));
        Assert.NotNull(direct);
        Assert.Null(direct!.Relay);
    }

    [Fact]
    public void PairingCodeRejectsMalformedInputs()
    {
        Assert.Null(PairingCode.TryParse(null));
        Assert.Null(PairingCode.TryParse(""));
        Assert.Null(PairingCode.TryParse("wrong-prefix:abc"));
        Assert.Null(PairingCode.TryParse(PairingCode.Prefix));
        Assert.Null(PairingCode.TryParse(PairingCode.Prefix + new string('A', 4097)));
        Assert.Null(PairingCode.TryParse(PairingCode.Prefix + "not+valid/base64url"));

        void ExpectRejected(Action<JsonObject> mutate)
        {
            var obj = ValidPairingPayload();
            mutate(obj);
            Assert.Null(PairingCode.TryParse(EncodePairingCodeJson(obj)));
        }

        ExpectRejected(o => o["version"] = 2);
        ExpectRejected(o => o["hostId"] = "has space");
        ExpectRejected(o => o["hostName"] = "   ");
        ExpectRejected(o => o["port"] = 0);
        ExpectRejected(o => o["port"] = 65536);
        ExpectRejected(o => o["port"] = 443.5);
        ExpectRejected(o => o["certFingerprint256"] = "not-hex");
        ExpectRejected(o => o["shortCode"] = "AB12CD34"); // missing hyphen
        ExpectRejected(o => o["pin"] = "12 3456"); // whitespace in pin
        ExpectRejected(o => o["pin"] = "12345");
        ExpectRejected(o => o["scope"] = "admin");
        ExpectRejected(o => o["expiresAt"] = 0);
        ExpectRejected(o => o["relay"] = new JsonObject { ["url"] = "https://evil.example.com", ["accessKey"] = new string('K', 43) });
    }

    // -----------------------------------------------------------------------
    // HostProof (fingerprint, shortCode, HMAC-SHA256 PIN proof, ML-DSA-65)
    // -----------------------------------------------------------------------

    [Fact]
    public void HostProofFingerprintShortCodePinAndHmacWork()
    {
        var rawFp = "ab:cd:ef:01:23:45:67:89:" + string.Join(':', Enumerable.Repeat("1a", 24));
        var norm = HostProof.NormalizeFingerprint(rawFp);
        Assert.NotNull(norm);
        Assert.Equal(64, norm!.Length);
        Assert.Equal(norm, norm.ToUpperInvariant());
        Assert.True(HostProof.FingerprintsEqual(rawFp, norm.ToLowerInvariant()));
        Assert.False(HostProof.FingerprintsEqual(rawFp, new string('0', 64)));
        Assert.Null(HostProof.NormalizeFingerprint("short"));
        Assert.Null(HostProof.NormalizeFingerprint(new string('Z', 64)));

        var certDer = Encoding.UTF8.GetBytes("sample-cert-der");
        Assert.Equal(Convert.ToHexString(SHA256.HashData(certDer)), HostProof.FingerprintOfCertificate(certDer));

        var hostId = HostProof.DeriveHostId(certDer);
        Assert.True(HostProof.IsHostId(hostId));
        Assert.False(HostProof.IsHostId(hostId.ToUpperInvariant()));
        Assert.False(HostProof.IsHostId("too-short"));

        // ShortCode format & normalization
        var shortCode = HostProof.FormatShortCode(hostId, rawFp);
        Assert.Equal(9, shortCode.Length);
        Assert.Equal('-', shortCode[4]);
        Assert.Equal(shortCode, HostProof.FormatShortCode(hostId, norm));
        Assert.Equal(shortCode, HostProof.NormalizeShortCode(shortCode.ToLowerInvariant()));
        Assert.Equal(shortCode, HostProof.NormalizeShortCode(shortCode.Replace("-", "")));
        Assert.Null(HostProof.NormalizeShortCode("1234-567"));
        Assert.Null(HostProof.NormalizeShortCode("ZZZZ-1234"));

        // PIN normalization
        Assert.Equal("012345", HostProof.NormalizePin(" 012 345 "));
        Assert.Null(HostProof.NormalizePin("12345"));
        Assert.Null(HostProof.NormalizePin("12345a"));

        // HMAC-SHA256 PIN proof matches exact protocol specification
        var pinProof = HostProof.ComputePinProof("654321", hostId, rawFp);
        var expectedHmac = HMACSHA256.HashData(
            Encoding.UTF8.GetBytes("654321"),
            Encoding.UTF8.GetBytes($"portato-pair-v1|{hostId}|{norm}"));
        Assert.Equal(HostProof.EncodeBase64Url(expectedHmac), pinProof);

        // PEM & Base64Url helpers
        var pem = "-----BEGIN PUBLIC KEY-----\n" + Convert.ToBase64String(certDer) + "\n-----END PUBLIC KEY-----";
        Assert.Equal(certDer, HostProof.DerFromPublicKeyPem(pem));
        Assert.Null(HostProof.DerFromPublicKeyPem("-----BEGIN RSA KEY-----\nabc\n-----END RSA KEY-----"));

        Assert.True(HostProof.TryDecodeBase64Url(HostProof.EncodeBase64Url(certDer), out var decoded));
        Assert.Equal(certDer, decoded);
        Assert.False(HostProof.TryDecodeBase64Url("", out _));
        Assert.False(HostProof.TryDecodeBase64Url("a", out _)); // mod 4 == 1
        Assert.False(HostProof.TryDecodeBase64Url("abc+def", out _));
    }

    [Fact]
    public void HostProofMlDsa65CertBindingRoundtripWhenSupported()
    {
        var fp = new string('B', 64);

#pragma warning disable SYSLIB5006
        if (!MLDsa.IsSupported)
        {
            Assert.False(HostProof.VerifyCertBinding(new string('0', 32), fp, "invalid", "invalid"));
            return;
        }

        using var key = MLDsa.GenerateKey(MLDsaAlgorithm.MLDsa65);
        var spkiDer = key.ExportSubjectPublicKeyInfo();
        var pem = "-----BEGIN PUBLIC KEY-----\n" + Convert.ToBase64String(spkiDer) + "\n-----END PUBLIC KEY-----";
        var hostId = HostProof.DeriveHostId(spkiDer);
        var msg = HostProof.CertBindingMessage(hostId, fp);
        var sig = key.SignData(msg);
        var sigB64 = HostProof.EncodeBase64Url(sig);

        Assert.True(HostProof.VerifyCertBinding(hostId, fp, pem, sigB64));
        // Wrong fingerprint
        Assert.False(HostProof.VerifyCertBinding(hostId, new string('C', 64), pem, sigB64));
        // Wrong hostId
        Assert.False(HostProof.VerifyCertBinding(new string('0', 32), fp, pem, sigB64));
        // Tampered signature
        sig[0] ^= 0xFF;
        Assert.False(HostProof.VerifyCertBinding(hostId, fp, pem, HostProof.EncodeBase64Url(sig)));

        // Wrong ML-DSA parameter set (ML-DSA-44 instead of ML-DSA-65) must be rejected
        using var key44 = MLDsa.GenerateKey(MLDsaAlgorithm.MLDsa44);
        var spki44 = key44.ExportSubjectPublicKeyInfo();
        var pem44 = "-----BEGIN PUBLIC KEY-----\n" + Convert.ToBase64String(spki44) + "\n-----END PUBLIC KEY-----";
        var hostId44 = HostProof.DeriveHostId(spki44);
        var sig44 = HostProof.EncodeBase64Url(key44.SignData(HostProof.CertBindingMessage(hostId44, fp)));
        Assert.False(HostProof.VerifyCertBinding(hostId44, fp, pem44, sig44));
#pragma warning restore SYSLIB5006
    }

    // -----------------------------------------------------------------------
    // RelayFrame & RelayAddress
    // -----------------------------------------------------------------------

    [Fact]
    public void RelayFrameEncodesAndDecodesAllFrameTypesAndSequences()
    {
        var payload = Encoding.UTF8.GetBytes("hello relay");
        var frames = new[]
        {
            RelayFrame.Open(1),
            RelayFrame.Data(1, payload),
            RelayFrame.Window(1, 65536),
            RelayFrame.Fin(1),
            RelayFrame.Reset(2, "host closed")
        };

        using var ms = new MemoryStream();
        foreach (var f in frames) ms.Write(f.Encode());

        var decoded = RelayFrame.DecodeAll(ms.ToArray());
        Assert.Equal(5, decoded.Count);
        Assert.Equal(RelayFrameType.Open, decoded[0].Type);
        Assert.Equal(1u, decoded[0].StreamId);
        Assert.Empty(decoded[0].Payload);

        Assert.Equal(RelayFrameType.Data, decoded[1].Type);
        Assert.Equal(payload, decoded[1].Payload);

        Assert.Equal(RelayFrameType.Window, decoded[2].Type);
        Assert.Equal(65536u, BinaryPrimitives.ReadUInt32BigEndian(decoded[2].Payload));

        Assert.Equal(RelayFrameType.Fin, decoded[3].Type);
        Assert.Equal(RelayFrameType.Reset, decoded[4].Type);
        Assert.Equal(2u, decoded[4].StreamId);
        Assert.Equal("host closed", Encoding.UTF8.GetString(decoded[4].Payload));

        // Reset truncates multi-byte UTF-8 safely at <= 256 bytes
        var longReason = new string('你', 120); // 360 bytes in UTF-8
        var reset = RelayFrame.Reset(3, longReason);
        Assert.True(reset.Payload.Length <= RelayFrame.MaxResetReasonBytes);
        Assert.Equal(0, reset.Payload.Length % 3);
    }

    [Fact]
    public void RelayFrameDecodeRejectsInvalidFrames()
    {
        Assert.Throws<InvalidDataException>(() => RelayFrame.DecodeAll([]));
        Assert.Throws<InvalidDataException>(() => RelayFrame.DecodeAll(new byte[4]));

        // StreamId == 0 rejected
        var zeroStream = RelayFrame.Open(0).Encode();
        Assert.Throws<InvalidDataException>(() => RelayFrame.DecodeAll(zeroStream));

        // Unknown type (99) rejected
        var badType = RelayFrame.Open(1).Encode();
        badType[4] = 99;
        Assert.Throws<InvalidDataException>(() => RelayFrame.DecodeAll(badType));

        // Open with non-empty payload rejected
        var openWithPayload = new RelayFrame(RelayFrameType.Open, 1, [1]).Encode();
        Assert.Throws<InvalidDataException>(() => RelayFrame.DecodeAll(openWithPayload));

        // Window with payload != 4 bytes rejected
        var badWindow = new RelayFrame(RelayFrameType.Window, 1, [1, 2]).Encode();
        Assert.Throws<InvalidDataException>(() => RelayFrame.DecodeAll(badWindow));

        // Truncated frame rejected
        var data = RelayFrame.Data(1, [1, 2, 3, 4]).Encode();
        Assert.Throws<InvalidDataException>(() => RelayFrame.DecodeAll(data.AsSpan(0, data.Length - 1)));
    }

    [Fact]
    public void RelayAddressValidatesWorkerOriginsAndKeys()
    {
        Assert.Equal("https://my-relay.acct1.workers.dev", RelayAddress.NormalizeOrigin("https://my-relay.acct1.workers.dev/"));
        Assert.Null(RelayAddress.NormalizeOrigin("https://my-relay.acct1.workers.dev/path"));
        Assert.Null(RelayAddress.NormalizeOrigin("https://evil.com"));
        Assert.Null(RelayAddress.NormalizeOrigin("http://127.0.0.1:8787"));
        Assert.Equal("http://127.0.0.1:8787", RelayAddress.NormalizeOrigin("http://127.0.0.1:8787", allowLocalHttp: true));

        Assert.True(RelayAddress.IsKey(new string('A', 43)));
        Assert.False(RelayAddress.IsKey(new string('A', 42)));
        Assert.False(RelayAddress.IsKey(new string('+', 43)));
    }

    // -----------------------------------------------------------------------
    // MdnsBrowser.ProcessPacket
    // -----------------------------------------------------------------------

    [Fact]
    public void MdnsBrowserProcessPacketParsesPtrSrvTxtAAndAaaaAndTtlZero()
    {
        var hostId = "0123456789abcdef0123456789abcdef";
        var instance = "studio._portato._tcp.local";
        var target = "studio.local";
        var now = new DateTimeOffset(2026, 6, 1, 12, 0, 0, TimeSpan.Zero);

        var packet = BuildMdnsResponse(
            answers:
            [
                BuildPtrRecord(MdnsBrowser.ServiceType, 120, instance),
                BuildSrvRecord(instance, 120, 8443, target),
                BuildTxtRecord(instance, 120, ["v=1", $"id={hostId}", "name=Studio Mac", "cap=inference", "pair=1", "hw=Mac"]),
                BuildARecord(target, 120, IPAddress.Parse("192.168.1.50")),
                BuildAaaaRecord(target, 120, IPAddress.Parse("fe80::1")), // link-local should be ignored
                BuildAaaaRecord(target, 120, IPAddress.Parse("2001:db8::50"))
            ]);

        using var browser = new MdnsBrowser();
        browser.ProcessPacket(packet, senderAddress: "192.168.1.99", now: now);

        var host = Assert.Single(browser.Hosts);
        Assert.Equal(hostId, host.Id);
        Assert.Equal("Studio Mac", host.Name);
        Assert.Equal("mac", host.DeviceKind);
        Assert.True(host.CanPair);
        Assert.Equal(8443, host.Port);
        Assert.Equal(["192.168.1.50", "2001:db8::50"], host.Addresses);

        // TTL=0 goodbye packet removes the service
        var goodbye = BuildMdnsResponse(answers: [BuildPtrRecord(MdnsBrowser.ServiceType, 0, instance)]);
        browser.ProcessPacket(goodbye, now: now.AddSeconds(5));
        Assert.Empty(browser.Hosts);
    }

    [Fact]
    public void MdnsBrowserFallsBackToSenderIpAndIgnoresQueriesAndMalformedPackets()
    {
        var hostId = "fedcba9876543210fedcba9876543210";
        var instance = "box._portato._tcp.local";
        var now = new DateTimeOffset(2026, 6, 1, 12, 0, 0, TimeSpan.Zero);

        var noAddrPacket = BuildMdnsResponse(
            answers:
            [
                BuildSrvRecord(instance, 60, 9443, "box.local"),
                BuildTxtRecord(instance, 60, ["v=1", $"id={hostId}", "cap=control", "hw=RTX Spark"])
            ]);

        using var browser = new MdnsBrowser();
        // Query packets (QR=0) are ignored
        browser.ProcessPacket(MdnsBrowser.EncodePtrQuery(MdnsBrowser.ServiceType), now: now);
        Assert.Empty(browser.Hosts);

        // Malformed / truncated packets do not throw
        browser.ProcessPacket([1, 2, 3], now: now);
        Assert.Empty(browser.Hosts);

        // Response without A/AAAA falls back to senderAddress
        browser.ProcessPacket(noAddrPacket, senderAddress: "10.0.0.5", now: now);
        var host = Assert.Single(browser.Hosts);
        Assert.Equal("box", host.Name); // falls back to service label
        Assert.Equal("rtx-spark", host.DeviceKind);
        Assert.Equal(["10.0.0.5"], host.Addresses);
        Assert.Equal(9443, host.Port);

        // Malformed TXT record with invalid length returns null
        Assert.Null(MdnsBrowser.DecodeTxtData([10, (byte)'a']));
        // ParseNearbyHost rejects wrong version or bad id
        Assert.Null(MdnsBrowser.ParseNearbyHost(new Dictionary<string, string> { ["v"] = "2", ["id"] = hostId }, "x"));
        Assert.Null(MdnsBrowser.ParseNearbyHost(new Dictionary<string, string> { ["v"] = "1", ["id"] = "bad" }, "x"));
    }

    [Fact]
    public void WebProblemRetryAfterAndIsUsableWork()
    {
        Assert.Equal(TimeSpan.FromMilliseconds(2500), WebProblem.RetryAfter(new Dictionary<string, string> { ["retry-after-ms"] = "2500" }));
        Assert.Equal(TimeSpan.FromSeconds(12), WebProblem.RetryAfter(new Dictionary<string, string> { ["retry-after"] = "12" }));
        Assert.Null(WebProblem.RetryAfter(new Dictionary<string, string> { ["retry-after"] = "999999" }));
        Assert.Null(WebProblem.RetryAfter(new Dictionary<string, string>()));

        Assert.True(WebProblem.IsUsable("sk-ant-valid_token.123"));
        Assert.False(WebProblem.IsUsable(""));
        Assert.False(WebProblem.IsUsable(null));
        Assert.False(WebProblem.IsUsable("has space"));
        Assert.False(WebProblem.IsUsable("has\nnewline"));
    }

    // -----------------------------------------------------------------------
    // LocalPortato
    // -----------------------------------------------------------------------

    [Theory]
    [InlineData("http://127.0.0.1:4100", true)]
    [InlineData("http://127.0.0.1:1", true)]
    [InlineData("http://127.0.0.1:65535", true)]
    [InlineData("http://127.0.0.1:4100/", false)]
    [InlineData("http://127.0.0.1", false)]
    [InlineData("http://127.0.0.1:04100", false)]
    [InlineData("http://127.0.0.1:70000", false)]
    [InlineData("http://127.0.0.1:0", false)]
    [InlineData("https://127.0.0.1:4100", false)]
    [InlineData("http://127.0.0.1:4100@example.com:80", false)]
    [InlineData("http://localhost:4100", false)]
    [InlineData("http://10.0.0.2:4100", false)]
    public void LocalPortatoStrictLoopbackValidation(string url, bool expected)
    {
        Assert.Equal(expected, LocalPortato.IsStrictLoopback(url));
    }

    [Fact]
    public void LocalPortatoReadsValidFileRemoteNameLegacyModelsAndRejectsInvalidCases()
    {
        var dir = Path.Combine(Path.GetTempPath(), $"legato-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        var file = Path.Combine(dir, "inference.json");
        try
        {
            var portatoClosed = new LocalPortato(file, () => false, _ => true);
            var portatoOpen = new LocalPortato(file, () => true, _ => true);

            // Missing file -> problem distinguishes closed vs open
            Assert.Null(portatoOpen.ReadEndpoint());
            Assert.Equal(WritingProblem.HostAway(LocalPortato.AppName), portatoClosed.Problem);
            Assert.True(portatoClosed.Problem!.IsPortatoClosed);
            Assert.True(portatoClosed.Problem!.IsOnThisDevice);
            Assert.Equal(WritingProblem.EngineOff(LocalPortato.PlaceName), portatoOpen.Problem);
            Assert.False(portatoOpen.Problem!.IsPortatoClosed);
            Assert.True(portatoOpen.Problem!.IsOnThisDevice);

            void WriteJson(JsonObject overrides)
            {
                var doc = new JsonObject
                {
                    ["version"] = 1,
                    ["pid"] = Environment.ProcessId,
                    ["url"] = "http://127.0.0.1:4100",
                    ["token"] = "valid-token",
                    ["models"] = new JsonArray()
                };
                foreach (var kv in overrides)
                    doc[kv.Key] = kv.Value?.DeepClone();
                File.WriteAllText(file, doc.ToJsonString());
            }

            // Valid basic endpoint
            WriteJson(new JsonObject());
            var ep = portatoOpen.ReadEndpoint();
            Assert.NotNull(ep);
            Assert.Equal("http://127.0.0.1:4100", ep!.Address);
            Assert.Equal("valid-token", ep.Token);
            Assert.Null(ep.RemoteName);
            Assert.Null(ep.StartModel);
            Assert.Null(portatoClosed.Problem);

            // startModel and remote.name
            WriteJson(new JsonObject
            {
                ["startModel"] = "beta-35b",
                ["remote"] = new JsonObject { ["name"] = "Studio Mac" }
            });
            var remoteEp = portatoOpen.ReadEndpoint();
            Assert.NotNull(remoteEp);
            Assert.Equal("beta-35b", remoteEp!.StartModel);
            Assert.Equal("Studio Mac", remoteEp.RemoteName);
            Assert.Equal(new LocalPortato.LocalStatus(true, "Studio Mac"), portatoOpen.Status);

            // Whitespace remote name falls back to "another computer"
            WriteJson(new JsonObject { ["remote"] = new JsonObject { ["name"] = "   " } });
            var unnamedEp = portatoOpen.ReadEndpoint();
            Assert.Equal(LocalPortato.Unnamed, unnamedEp!.RemoteName);
            Assert.Equal("Another computer", unnamedEp.ProblemAppName);

            // Legacy /remote/ and C:\remote\ model paths
            WriteJson(new JsonObject
            {
                ["models"] = new JsonArray(new JsonObject { ["name"] = "m", ["path"] = "/remote/abc/m" })
            });
            Assert.Equal(LocalPortato.Unnamed, portatoOpen.Status.RemoteName);

            WriteJson(new JsonObject
            {
                ["models"] = new JsonArray(new JsonObject { ["name"] = "m", ["path"] = @"C:\remote\abc\m" })
            });
            Assert.Equal(LocalPortato.Unnamed, portatoOpen.Status.RemoteName);

            // Invalid fields return null
            foreach (var bad in new[]
            {
                new JsonObject { ["version"] = 2 },
                new JsonObject { ["url"] = "http://localhost:4100" },
                new JsonObject { ["token"] = "" },
                new JsonObject { ["token"] = "a\nb" },
                new JsonObject { ["pid"] = 0 },
                new JsonObject { ["pid"] = -1 },
                new JsonObject { ["pid"] = 99_999_999 }
            })
            {
                WriteJson(bad);
                Assert.Null(portatoOpen.ReadEndpoint());
            }

            // Failed security validator rejects valid file
            WriteJson(new JsonObject());
            var insecure = new LocalPortato(file, () => true, _ => false);
            Assert.Null(insecure.ReadEndpoint());

            // Directory path rejected
            Assert.Null(new LocalPortato(dir, () => true, _ => true).ReadEndpoint());

            // Corrupt JSON rejected
            File.WriteAllText(file, "{not valid json");
            Assert.Null(portatoOpen.ReadEndpoint());

            // HostId helper accepts both this-pc and legacy this-mac
            Assert.True(LocalPortato.IsLocalHostId(LocalPortato.HostId));
            Assert.True(LocalPortato.IsLocalHostId(LocalPortato.LegacyMacHostId));
            Assert.False(LocalPortato.IsLocalHostId("0123456789abcdef0123456789abcdef"));
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch { }
        }
    }

    [Fact]
    public void LocalPortatoWindowsSddlValidationChecksOwnerAndTrustees()
    {
        const string userSid = "S-1-5-21-1000-2000-3000-1001";

        // Private protected DACL: user + SYSTEM + Administrators
        var good = LocalPortato.IsPrivateWindowsSddl(
            $"O:{userSid}G:S-1-5-21-1000-2000-3000-513D:P(A;;FA;;;{userSid})(A;;FA;;;SY)(A;;FA;;;BA)",
            userSid);
        Assert.True(good.Ok);
        Assert.True(good.ProtectedDacl);

        // Everyone (WD) allowed -> rejected
        var worldReadable = LocalPortato.IsPrivateWindowsSddl(
            $"O:{userSid}D:P(A;;FA;;;{userSid})(A;;FR;;;WD)",
            userSid);
        Assert.False(worldReadable.Ok);

        // Builtin Users (BU) allowed -> rejected
        var usersReadable = LocalPortato.IsPrivateWindowsSddl(
            $"O:{userSid}D:P(A;;FA;;;{userSid})(A;;FR;;;BU)",
            userSid);
        Assert.False(usersReadable.Ok);

        // Different owner -> rejected
        var wrongOwner = LocalPortato.IsPrivateWindowsSddl(
            $"O:S-1-5-21-1000-2000-3000-1002D:P(A;;FA;;;{userSid})",
            userSid);
        Assert.False(wrongOwner.Ok);

        // Explicit deny ACE for Everyone is fine alongside user allow ACE
        var withDeny = LocalPortato.IsPrivateWindowsSddl(
            $"O:{userSid}D:AI(D;;FA;;;WD)(A;;FA;;;{userSid})",
            userSid);
        Assert.True(withDeny.Ok);
        Assert.False(withDeny.ProtectedDacl);
    }

    // -----------------------------------------------------------------------
    // ModelNames & ModelTitle
    // -----------------------------------------------------------------------

    [Fact]
    public void ModelNamesPrettyNameAndDefaultsWork()
    {
        Assert.Equal("Claude Sonnet 5.6", Provider.Claude.PrettyName("claude-sonnet-5-6"));
        Assert.Equal("Claude Sonnet 5.6", Provider.Claude.PrettyName("claude-sonnet-5-6-20260101"));
        Assert.Equal("Gemini 3.5 Flash-Lite", Provider.Gemini.PrettyName("gemini-3.5-flash-lite"));
        Assert.Equal("GPT-6.1 Terra", Provider.OpenAI.PrettyName("gpt-6.1-terra"));
        Assert.Equal("GPT-6.2 Sol", Provider.OpenAI.PrettyName("gpt-6.2-sol"));
        Assert.Equal("Qwen4-35B-A3B", Provider.Portato.PrettyName("Qwen4-35B-A3B"));

        Assert.Null(Provider.Portato.DefaultModel(PromptTask.Check));
        Assert.Equal("claude-haiku-5-5", Provider.Claude.DefaultModel(PromptTask.Check));
        Assert.Equal("claude-sonnet-5-6", Provider.Claude.DefaultModel(PromptTask.Rewrite));
        Assert.Equal("gpt-6-luna", Provider.OpenAI.DefaultModel(PromptTask.Check));
        Assert.Equal("gpt-6.1-terra", Provider.OpenAI.DefaultModel(PromptTask.Rewrite));
        Assert.Equal("gemini-3.5-flash-lite", Provider.Gemini.DefaultModel(PromptTask.Check));
        Assert.Equal("gemini-helium", Provider.Gemini.DefaultModel(PromptTask.Rewrite));

        var customChoice = new ModelChoice(Check: "custom-check", Rewrite: null);
        Assert.Equal("custom-check", Provider.Claude.ModelFor(PromptTask.Check, customChoice));
        Assert.Equal("claude-sonnet-5-6", Provider.Claude.ModelFor(PromptTask.Rewrite, customChoice));

        Assert.Equal("GPT-6.3 Astra", OpenAIModel.Info("gpt-6.3-astra")?.Name);
        Assert.Null(OpenAIModel.Info("gpt-6-astra-image"));
    }

    [Theory]
    [InlineData("Qwen4-35B-A3B", "Qwen 4 35B-A3B")]
    [InlineData("qwen4-35b-a3b", "Qwen 4 35B-A3B")]
    [InlineData("Qwen3.8-27B", "Qwen 3.8 27B")]
    [InlineData("Qwen3.8-Flash-Next", "Qwen 3.8 Flash Next")]
    [InlineData("Muse-Glimmer-1.5-30B", "Muse Glimmer 1.5 30B")]
    [InlineData("Hy4-flash", "Hy 4 Flash")]
    [InlineData("Gemma-4-12B", "Gemma 4 12B")]
    [InlineData("gemma-4-26b-a4b-it", "Gemma 4 26B-A4B it")]
    [InlineData("Nemotron-3.5-Lightning-30B-A3B", "Nemotron 3.5 Lightning 30B-A3B")]
    [InlineData("LFM2.5-1.2B", "LFM 2.5 1.2B")]
    [InlineData("Agents-A1-35B", "Agents A1 35B")]
    [InlineData("mlx-community/Qwen3-8B", "Qwen 3 8B")]
    [InlineData("Beta 35B", "Beta 35B")]
    [InlineData("", "")]
    [InlineData("-", "-")]
    public void ModelTitleFormatsOpenWeightNames(string baseName, string expected)
    {
        Assert.Equal(expected, ModelTitle.Words(baseName));
    }

    // -----------------------------------------------------------------------
    // DNS wire packet builders for MdnsBrowser tests
    // -----------------------------------------------------------------------

    private static byte[] BuildMdnsResponse(IReadOnlyList<byte[]> answers, IReadOnlyList<byte[]>? additionals = null)
    {
        additionals ??= [];
        using var ms = new MemoryStream();
        Span<byte> hdr = stackalloc byte[12];
        BinaryPrimitives.WriteUInt16BigEndian(hdr.Slice(2, 2), 0x8400); // QR=1, AA=1
        BinaryPrimitives.WriteUInt16BigEndian(hdr.Slice(6, 2), (ushort)answers.Count);
        BinaryPrimitives.WriteUInt16BigEndian(hdr.Slice(10, 2), (ushort)additionals.Count);
        ms.Write(hdr);
        foreach (var rec in answers) ms.Write(rec);
        foreach (var rec in additionals) ms.Write(rec);
        return ms.ToArray();
    }

    private static byte[] BuildRecord(string name, ushort type, uint ttl, byte[] rdata)
    {
        using var ms = new MemoryStream();
        ms.Write(MdnsBrowser.EncodeDnsName(name));
        Span<byte> meta = stackalloc byte[10];
        BinaryPrimitives.WriteUInt16BigEndian(meta.Slice(0, 2), type);
        BinaryPrimitives.WriteUInt16BigEndian(meta.Slice(2, 2), MdnsBrowser.DnsClassIn);
        BinaryPrimitives.WriteUInt32BigEndian(meta.Slice(4, 4), ttl);
        BinaryPrimitives.WriteUInt16BigEndian(meta.Slice(8, 2), (ushort)rdata.Length);
        ms.Write(meta);
        ms.Write(rdata);
        return ms.ToArray();
    }

    private static byte[] BuildPtrRecord(string name, uint ttl, string target) =>
        BuildRecord(name, MdnsBrowser.DnsTypePtr, ttl, MdnsBrowser.EncodeDnsName(target));

    private static byte[] BuildSrvRecord(string name, uint ttl, int port, string target)
    {
        var targetBytes = MdnsBrowser.EncodeDnsName(target);
        var rdata = new byte[6 + targetBytes.Length];
        BinaryPrimitives.WriteUInt16BigEndian(rdata.AsSpan(4, 2), (ushort)port);
        targetBytes.CopyTo(rdata, 6);
        return BuildRecord(name, MdnsBrowser.DnsTypeSrv, ttl, rdata);
    }

    private static byte[] BuildTxtRecord(string name, uint ttl, IEnumerable<string> entries)
    {
        using var ms = new MemoryStream();
        foreach (var entry in entries)
        {
            var bytes = Encoding.UTF8.GetBytes(entry);
            ms.WriteByte((byte)bytes.Length);
            ms.Write(bytes);
        }
        return BuildRecord(name, MdnsBrowser.DnsTypeTxt, ttl, ms.ToArray());
    }

    private static byte[] BuildARecord(string name, uint ttl, IPAddress ip) =>
        BuildRecord(name, MdnsBrowser.DnsTypeA, ttl, ip.GetAddressBytes());

    private static byte[] BuildAaaaRecord(string name, uint ttl, IPAddress ip) =>
        BuildRecord(name, MdnsBrowser.DnsTypeAaaa, ttl, ip.GetAddressBytes());
}
