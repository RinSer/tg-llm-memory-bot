package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/RinSer/tg-llm-memory-bot/llm"
	"golang.org/x/net/html"
)

const (
	fetchURLTimeout   = 15 * time.Second
	maxFetchBodyBytes = 2 << 20 // 2 MiB
)

// FetchURLTool implements Executor for a "fetch_url" tool: fetch a page
// and return its readable text, guarded against SSRF via isSafeURL.
type FetchURLTool struct{}

func (t *FetchURLTool) Tool() llm.Tool {
	return llm.Tool{
		Name:        "fetch_url",
		Description: "Fetch a web page by URL and return its readable text content.",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"url": map[string]any{"type": "string", "description": "The URL to fetch"},
			},
			"required": []string{"url"},
		},
	}
}

func (t *FetchURLTool) Execute(ctx context.Context, argsJSON string) (string, error) {
	var args struct {
		URL string `json:"url"`
	}
	if err := json.Unmarshal([]byte(argsJSON), &args); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}

	ctx, cancel := context.WithTimeout(ctx, fetchURLTimeout)
	defer cancel()

	// Checked before the first request too -- safeHTTPClient's
	// CheckRedirect only re-validates *redirect* hops, not this initial
	// one.
	if err := isSafeURL(ctx, args.URL); err != nil {
		return "", err
	}
	return fetchAndExtract(ctx, args.URL)
}

// fetchAndExtract does the actual request/parse/truncate work, once the
// caller has already established the URL is safe to fetch. Split out from
// Execute so tests can exercise the fetch/extraction mechanics against an
// httptest server without tripping the SSRF guard, which -- correctly --
// refuses httptest's own loopback address; the guard itself is covered
// separately in ssrf_test.go and by TestFetchURLToolRejectsPrivateAddress.
func fetchAndExtract(ctx context.Context, rawURL string) (string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return "", fmt.Errorf("invalid URL: %w", err)
	}
	req.Header.Set("User-Agent", "tg-llm-memory-bot/1.0 (+fetch_url tool)")

	resp, err := safeHTTPClient(fetchURLTimeout).Do(req)
	if err != nil {
		return "", fmt.Errorf("fetch failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("fetch returned %s", resp.Status)
	}

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxFetchBodyBytes))
	if err != nil {
		return "", fmt.Errorf("read response: %w", err)
	}

	text := string(body)
	if strings.Contains(resp.Header.Get("Content-Type"), "html") {
		text = extractVisibleText(text)
	}
	text = strings.TrimSpace(text)
	if text == "" {
		return "", fmt.Errorf("no readable text content at this URL")
	}
	return Truncate(text, MaxResultRunes), nil
}

// extractVisibleText walks a parsed HTML document collecting text-node
// content, skipping <script>/<style> bodies entirely. It's a plain-text
// approximation, not a layout-aware renderer -- good enough for a model
// to read a page's content, not for reproducing its structure.
func extractVisibleText(htmlSrc string) string {
	doc, err := html.Parse(strings.NewReader(htmlSrc))
	if err != nil {
		return htmlSrc // best-effort: fall back to the raw source
	}
	var b strings.Builder
	var walk func(*html.Node)
	walk = func(n *html.Node) {
		if n.Type == html.ElementNode && (n.Data == "script" || n.Data == "style") {
			return
		}
		if n.Type == html.TextNode {
			if t := strings.TrimSpace(n.Data); t != "" {
				b.WriteString(t)
				b.WriteString("\n")
			}
		}
		for c := n.FirstChild; c != nil; c = c.NextSibling {
			walk(c)
		}
	}
	walk(doc)
	return b.String()
}
