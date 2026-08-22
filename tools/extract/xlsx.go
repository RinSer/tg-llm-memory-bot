package extract

import (
	"fmt"
	"strings"

	"github.com/xuri/excelize/v2"
)

type xlsxExtractor struct{}

func (xlsxExtractor) Handles(ext, mimeType string) bool {
	switch ext {
	case ".xlsx", ".xlsm", ".xltx":
		return true
	}
	return strings.Contains(mimeType, "spreadsheetml")
}

func (xlsxExtractor) Extract(path string, opt Options) (string, error) {
	f, err := excelize.OpenFile(path)
	if err != nil {
		return "", fmt.Errorf("open xlsx: %w", err)
	}
	defer f.Close()

	sheets := f.GetSheetList()
	if len(sheets) == 0 {
		return "", fmt.Errorf("no sheets found")
	}

	if opt.Sheet != "" {
		found := false
		for _, s := range sheets {
			if strings.EqualFold(s, opt.Sheet) {
				sheets, found = []string{s}, true
				break
			}
		}
		if !found {
			return "", fmt.Errorf("sheet %q not found; available sheets: %s", opt.Sheet, strings.Join(f.GetSheetList(), ", "))
		}
	}

	var b strings.Builder
	for _, sheet := range sheets {
		rows, err := f.GetRows(sheet)
		if err != nil {
			return "", fmt.Errorf("read sheet %q: %w", sheet, err)
		}
		cols := 0
		for _, r := range rows {
			if len(r) > cols {
				cols = len(r)
			}
		}
		fmt.Fprintf(&b, "# Sheet: %s (%d rows x %d cols)\n", sheet, len(rows), cols)
		for i, row := range rows {
			if i >= opt.MaxSheetRows {
				fmt.Fprintf(&b, "… %d more rows\n", len(rows)-opt.MaxSheetRows)
				break
			}
			b.WriteString(strings.Join(row, ","))
			b.WriteString("\n")
		}
		b.WriteString("\n")
	}
	return strings.TrimSpace(b.String()), nil
}
