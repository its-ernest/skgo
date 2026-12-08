package transform

import (
	"testing"
)

func TestOneHotEncoder(t *testing.T) {
	X := [][]string{
		{"red", "small"},
		{"blue", "large"},
		{"green", "medium"},
		{"red", "large"},
	}

	enc := NewOneHotEncoder()
	out, err := enc.FitTransform(X)
	if err != nil {
		t.Fatalf("FitTransform: %v", err)
	}

	// 3 colors + 3 sizes = 6 output columns
	if len(out) != 4 || len(out[0]) != 6 {
		t.Fatalf("unexpected output shape: %dx%d, want 4x6", len(out), len(out[0]))
	}

	// Check categories are sorted alphabetically
	cats := enc.Categories()
	if len(cats) != 2 {
		t.Fatalf("expected 2 feature categories, got %d", len(cats))
	}
	if len(cats[0]) != 3 || cats[0][0] != "blue" || cats[0][1] != "green" || cats[0][2] != "red" {
		t.Fatalf("unexpected color categories: %v", cats[0])
	}
	if len(cats[1]) != 3 || cats[1][0] != "large" || cats[1][1] != "medium" || cats[1][2] != "small" {
		t.Fatalf("unexpected size categories: %v", cats[1])
	}

	// Check first row: red -> [0,0,1], small -> [0,0,1] => [0,0,1,0,0,1]
	if out[0][2] != 1 || out[0][5] != 1 {
		t.Fatalf("row 0 encoding incorrect: %v", out[0])
	}

	// Check second row: blue -> [1,0,0], large -> [1,0,0] => [1,0,0,1,0,0]
	if out[1][0] != 1 || out[1][3] != 1 {
		t.Fatalf("row 1 encoding incorrect: %v", out[1])
	}
}

func TestOneHotEncoderUnknownCategory(t *testing.T) {
	X := [][]string{{"red"}, {"blue"}}
	enc := NewOneHotEncoder()
	if err := enc.Fit(X); err != nil {
		t.Fatalf("Fit: %v", err)
	}

	// Transform with unknown category
	out, err := enc.Transform([][]string{{"green"}})
	if err != nil {
		t.Fatalf("Transform: %v", err)
	}
	// Unknown category should be all zeros
	if out[0][0] != 0 || out[0][1] != 0 {
		t.Fatalf("unknown category should be all zeros: %v", out[0])
	}
}

func TestOneHotEncoderNotFitted(t *testing.T) {
	enc := NewOneHotEncoder()
	if _, err := enc.Transform([][]string{{"red"}}); err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestOneHotEncoderInvalidInput(t *testing.T) {
	enc := NewOneHotEncoder()
	// Empty
	if err := enc.Fit([][]string{}); err == nil {
		t.Fatal("expected error for empty")
	}
	// Ragged
	if err := enc.Fit([][]string{{"a"}, {"b", "c"}}); err == nil {
		t.Fatal("expected error for ragged")
	}
}

func TestLabelEncoder(t *testing.T) {
	y := []string{"spam", "ham", "spam", "ham", "spam"}
	enc := NewLabelEncoder()
	encoded, err := enc.FitTransform(y)
	if err != nil {
		t.Fatalf("FitTransform: %v", err)
	}

	// Classes sorted alphabetically: ham=0, spam=1
	if len(enc.Classes()) != 2 || enc.Classes()[0] != "ham" || enc.Classes()[1] != "spam" {
		t.Fatalf("unexpected classes: %v", enc.Classes())
	}

	// Check encoding
	expected := []int{1, 0, 1, 0, 1}
	for i := range encoded {
		if encoded[i] != expected[i] {
			t.Fatalf("index %d: got %d, want %d", i, encoded[i], expected[i])
		}
	}

	// InverseTransform
	decoded, err := enc.InverseTransform(encoded)
	if err != nil {
		t.Fatalf("InverseTransform: %v", err)
	}
	for i := range decoded {
		if decoded[i] != y[i] {
			t.Fatalf("index %d: got %q, want %q", i, decoded[i], y[i])
		}
	}
}

func TestLabelEncoderTransform(t *testing.T) {
	y := []string{"cat", "dog", "bird"}
	enc := NewLabelEncoder()
	if err := enc.Fit(y); err != nil {
		t.Fatalf("Fit: %v", err)
	}

	encoded, err := enc.Transform([]string{"dog", "cat", "bird"})
	if err != nil {
		t.Fatalf("Transform: %v", err)
	}
	// Sorted: bird=0, cat=1, dog=2
	if encoded[0] != 2 || encoded[1] != 1 || encoded[2] != 0 {
		t.Fatalf("unexpected encoding: %v", encoded)
	}
}

func TestLabelEncoderUnknownLabel(t *testing.T) {
	enc := NewLabelEncoder()
	if err := enc.Fit([]string{"a", "b"}); err != nil {
		t.Fatalf("Fit: %v", err)
	}
	if _, err := enc.Transform([]string{"c"}); err == nil {
		t.Fatal("expected error for unknown label")
	}
}

func TestLabelEncoderNotFitted(t *testing.T) {
	enc := NewLabelEncoder()
	if _, err := enc.Transform([]string{"a"}); err == nil {
		t.Fatal("expected ErrNotFitted")
	}
	if _, err := enc.InverseTransform([]int{0}); err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestLabelEncoderInvalidInput(t *testing.T) {
	enc := NewLabelEncoder()
	if err := enc.Fit([]string{}); err == nil {
		t.Fatal("expected error for empty labels")
	}
}
