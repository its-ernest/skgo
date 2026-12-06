package skgo

// Option is a functional option for a configuration value of type T. Packages
// define their own configuration struct and expose helpers that return
// Option[Config], keeping the public API Go-idiomatic and extensible.
type Option[T any] func(*T)

// Apply applies the options to a configuration value and returns it. It is a
// convenience for constructors that accept variadic options.
func Apply[T any, O ~func(*T)](cfg *T, opts []O) *T {
	for _, opt := range opts {
		opt(cfg)
	}
	return cfg
}
