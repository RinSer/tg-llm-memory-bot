package extract

import (
	"fmt"
	"strings"

	"github.com/extrame/xls"
)

type xlsExtractor struct{}

func (xlsExtractor) Handles(ext, mimeType string) bool {
	return ext == ".xls" || mimeType == "application/vnd.ms-excel"
}

func (xlsExtractor) Extract(path string, opt Options) (string, error) {
	wb, err := xls.Open(path, "utf-8")
	if err != nil {
		return "", fmt.Errorf("open xls: %w", err)
	}

	n := wb.NumSheets()
	if n == 0 {
		return "", fmt.Errorf("no sheets found")
	}

	var b strings.Builder
	sheetMatched := opt.Sheet == ""
	for i := 0; i < n; i++ {
		sheet := wb.GetSheet(i)
		if sheet == nil {
			continue
		}
		if opt.Sheet != "" && !strings.EqualFold(sheet.Name, opt.Sheet) {
			continue
		}
		sheetMatched = true

		rowCount := int(sheet.MaxRow) + 1
		fmt.Fprintf(&b, "# Sheet: %s (%d rows)\n", sheet.Name, rowCount)
		for r := 0; r < rowCount; r++ {
			if r >= opt.MaxSheetRows {
				fmt.Fprintf(&b, "… %d more rows\n", rowCount-opt.MaxSheetRows)
				break
			}
			row := sheet.Row(r)
			if row == nil {
				b.WriteString("\n")
				continue
			}
			var cells []string
			for c := row.FirstCol(); c < row.LastCol(); c++ {
				cells = append(cells, row.Col(c))
			}
			b.WriteString(strings.Join(cells, ","))
			b.WriteString("\n")
		}
		b.WriteString("\n")
	}
	if !sheetMatched {
		return "", fmt.Errorf("sheet %q not found", opt.Sheet)
	}
	result := strings.TrimSpace(b.String())
	if result == "" {
		return "", fmt.Errorf("no data extracted")
	}
	return result, nil
}
