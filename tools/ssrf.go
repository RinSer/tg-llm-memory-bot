package tools

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"time"
)

// maxRedirects bounds how many redirect hops safeHTTPClient will follow --
// mainly so a redirect loop can't hang a tool call forever, on top of the
// per-call timeout each tool already sets.
const maxRedirects = 5

// isSafeURL rejects any URL a tool (fetch_url, or web_search's own
// optional page fetch) must never be allowed to reach: non-HTTP(S)
// schemes, and any hostname that resolves to a loopback, private,
// link-local, or cloud-metadata address. This is the SSRF guard --
// without it, a malicious or compromised page could direct the bot to
// fetch http://169.254.169.254/ or http://localhost:<internal-port>/ on
// its own network.
func isSafeURL(ctx context.Context, raw string) error {
	u, err := url.Parse(raw)
	if err != nil {
		return fmt.Errorf("invalid URL: %w", err)
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return fmt.Errorf("unsupported URL scheme %q (only http/https are allowed)", u.Scheme)
	}
	host := u.Hostname()
	if host == "" {
		return fmt.Errorf("URL has no host")
	}

	ips, err := net.DefaultResolver.LookupIPAddr(ctx, host)
	if err != nil {
		return fmt.Errorf("resolve host %q: %w", host, err)
	}
	if len(ips) == 0 {
		return fmt.Errorf("host %q did not resolve to any address", host)
	}
	for _, ip := range ips {
		if isPrivateOrLocal(ip.IP) {
			return fmt.Errorf("refusing to fetch %s: resolves to a private/internal address (%s)", raw, ip.IP)
		}
	}
	return nil
}

// cloudMetadataIP is the well-known link-local address cloud providers
// (AWS, GCP, Azure) serve instance metadata -- including credentials --
// from. It's technically link-local (169.254.0.0/16), which
// IsLinkLocalUnicast already catches, but it's called out explicitly since
// it's the single most common real-world SSRF target.
var cloudMetadataIP = net.IPv4(169, 254, 169, 254)

func isPrivateOrLocal(ip net.IP) bool {
	return ip.IsLoopback() ||
		ip.IsPrivate() ||
		ip.IsLinkLocalUnicast() ||
		ip.IsLinkLocalMulticast() ||
		ip.IsUnspecified() ||
		ip.Equal(cloudMetadataIP)
}

// safeHTTPClient returns a client whose CheckRedirect re-validates every
// redirect hop via isSafeURL -- the initial URL is checked separately by
// the caller before the first request, since CheckRedirect only fires on
// redirects, not the first request.
func safeHTTPClient(timeout time.Duration) *http.Client {
	return &http.Client{
		Timeout: timeout,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) >= maxRedirects {
				return fmt.Errorf("too many redirects (limit %d)", maxRedirects)
			}
			return isSafeURL(req.Context(), req.URL.String())
		},
	}
}
