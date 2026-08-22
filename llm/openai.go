package llm

import (
	"context"

	"github.com/tmc/langchaingo/llms/openai"
)

// OpenAIModel is a hardcoded selection of chat-capable OpenAI models.
type OpenAIModel string

const (
	OpenAIModelGPT56Sol   OpenAIModel = "gpt-5.6-sol"
	OpenAIModelGPT56Terra OpenAIModel = "gpt-5.6-terra"
	OpenAIModelGPT56Luna  OpenAIModel = "gpt-5.6-luna"
	OpenAIModelGPT4oMini  OpenAIModel = "gpt-4o-mini"
	OpenAIModelGPT4o      OpenAIModel = "gpt-4o"
	OpenAIModelGPT41Nano  OpenAIModel = "gpt-4.1-nano"
	OpenAIModelGPT41Mini  OpenAIModel = "gpt-4.1-mini"
	OpenAIModelGPT41      OpenAIModel = "gpt-4.1"
	OpenAIModelO3Mini     OpenAIModel = "o3-mini"
	OpenAIModelO1Mini     OpenAIModel = "o1-mini"
)

// OpenAIModels lists the selectable models, in display order.
var OpenAIModels = []OpenAIModel{
	OpenAIModelGPT56Sol,
	OpenAIModelGPT56Terra,
	OpenAIModelGPT56Luna,
	OpenAIModelGPT4oMini,
	OpenAIModelGPT4o,
	OpenAIModelGPT41Nano,
	OpenAIModelGPT41Mini,
	OpenAIModelGPT41,
	OpenAIModelO3Mini,
	OpenAIModelO1Mini,
}

// openAIToolCapableModels/openAIVisionCapableModels are hand-maintained
// next to OpenAIModels, for the same reason CLAUDE.md gives for that list
// itself: there's no cheap way to ask a remote paid API "what should I let
// the user pick," so this has to be kept in sync by hand against OpenAI's
// own model docs. o1-mini supports neither (a reasoning-only model with no
// function-calling or image input); o3-mini supports tool calling but not
// vision.
var openAIToolCapableModels = map[OpenAIModel]bool{
	OpenAIModelGPT56Sol:   true,
	OpenAIModelGPT56Terra: true,
	OpenAIModelGPT56Luna:  true,
	OpenAIModelGPT4oMini:  true,
	OpenAIModelGPT4o:      true,
	OpenAIModelGPT41Nano:  true,
	OpenAIModelGPT41Mini:  true,
	OpenAIModelGPT41:      true,
	OpenAIModelO3Mini:     true,
	OpenAIModelO1Mini:     false,
}

var openAIVisionCapableModels = map[OpenAIModel]bool{
	OpenAIModelGPT56Sol:   true,
	OpenAIModelGPT56Terra: true,
	OpenAIModelGPT56Luna:  true,
	OpenAIModelGPT4oMini:  true,
	OpenAIModelGPT4o:      true,
	OpenAIModelGPT41Nano:  true,
	OpenAIModelGPT41Mini:  true,
	OpenAIModelGPT41:      true,
	OpenAIModelO3Mini:     false,
	OpenAIModelO1Mini:     false,
}

type opanai struct {
	model *openai.LLM
}

func newOpenAI(model, apiToken string) (*opanai, error) {
	llm, err := openai.New(
		openai.WithModel(model),
		openai.WithToken(apiToken),
		// See newStreamingHTTPClient: no overall request timeout, since a
		// long generation can legitimately run for minutes -- bounding is
		// done via context instead.
		openai.WithHTTPClient(newStreamingHTTPClient()),
	)
	return &opanai{llm}, err
}

func (o *opanai) Generate(ctx context.Context, messages []Message) (string, error) {
	return generate(ctx, o.model, messages)
}

func (o *opanai) GenerateStream(ctx context.Context, messages []Message, onChunk func(string)) (string, error) {
	return generateStream(ctx, o.model, messages, onChunk)
}

func (o *opanai) GenerateWithTools(ctx context.Context, messages []Message, tools []Tool, onChunk func(string)) (Response, error) {
	return generateWithToolsOpenAI(ctx, o.model, messages, tools, onChunk)
}

func (o *opanai) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	return o.model.CreateEmbedding(ctx, texts)
}
