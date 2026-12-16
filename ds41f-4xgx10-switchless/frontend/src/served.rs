//! The settings pico serves with, as the defaults of `dsfront serve`: a start with no settings of these runs the
//! measured configuration. Each can still be given another value; `--no-thinking` turns thinking off. What describes one
//! machine (the tokenizer's path, the node samplers' and media worker's addresses, the fan tool) is not here.

pub const MODEL_NAME: &str = "deepseek-v4.1-flash-1214";
/// The served name of the previous checkpoint: still accepted, with and without `-ablit`.
pub const LEGACY_MODEL_NAME: &str = "deepseek-v4.1-flash-1017";
pub const THINKING: bool = true;
pub const MAX_TOKENS: u32 = 1_048_576;
pub const TEMPERATURE: f32 = 1.0;
/// DeepSeek's documented default for deepseek-flash in thinking mode (api-docs.deepseek.com/api/create-chat-completion: "In
/// thinking mode, the default is 1.0"); without thinking top_p is 1.0 whatever is given.
pub const TOP_P: f32 = 1.0;
/// The most memory the process may hold, in MiB: the same number as the engine's `--front-mib`.
pub const FRONT_MIB: usize = 840;
/// Seconds a request waits while the engine is down (the ring lent, or a restart) before a 503 (`--hold-s`).
pub const HOLD_S: u64 = 900;

/// The sampling defaults a start may give (`--temperature`, `--top-p`): inside DeepSeek's documented ranges, the ones a request's
/// values are checked against (temperature 0 to 2, top_p above 0 and at most 1; api-docs.deepseek.com/api/create-chat-completion).
pub fn check_sampling(temperature: f32, top_p: f32) -> Result<(), String> {
    if !(0.0..=2.0).contains(&temperature) {
        return Err(format!("--temperature {temperature}: the valid range is [0, 2]"));
    }
    if !(top_p > 0.0 && top_p <= 1.0) {
        return Err(format!("--top-p {top_p}: the valid range is (0, 1]"));
    }
    Ok(())
}

/// The names a request may still send for the 1017 engine's two models, each with whether it asks for the
/// edit; only for the default served name. Neither is listed by `/v1/models`.
pub fn legacy_names(served: &str, ablit_alias: bool) -> Vec<(String, bool)> {
    if served != MODEL_NAME {
        return Vec::new();
    }
    let mut names = vec![(LEGACY_MODEL_NAME.to_string(), false)];
    if ablit_alias {
        names.push((format!("{LEGACY_MODEL_NAME}-ablit"), true));
    }
    names
}

/// Thinking for requests that do not say: on, unless `--no-thinking` is given. `--thinking` spells the default out; when
/// both are given, the later one wins.
pub fn default_thinking(args: &[String]) -> bool {
    args.iter().rev().find(|a| *a == "--thinking" || *a == "--no-thinking").map_or(THINKING, |a| a == "--thinking")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    /// The served list, as the settings file holds it (FRONT_ARGS without the machine's own values).
    #[test]
    fn the_served_list() {
        assert_eq!(MODEL_NAME, "deepseek-v4.1-flash-1214");
        assert_eq!(MAX_TOKENS, 1_048_576);
        assert_eq!(TEMPERATURE, 1.0);
        assert_eq!(TOP_P, 1.0);
        assert_eq!(FRONT_MIB, 840);
        assert_eq!(HOLD_S, 900);
        assert!(default_thinking(&args("dsfront serve")), "thinking on unless turned off");
    }

    #[test]
    fn the_1017_names_stay_answerable() {
        assert_eq!(
            legacy_names(MODEL_NAME, true),
            vec![("deepseek-v4.1-flash-1017".to_string(), false), ("deepseek-v4.1-flash-1017-ablit".to_string(), true)]
        );
        assert_eq!(legacy_names(MODEL_NAME, false), vec![("deepseek-v4.1-flash-1017".to_string(), false)], "no edit served: no name that asks for it");
        assert!(legacy_names("m", true).is_empty());
        assert!(legacy_names("deepseek-v4.1-flash-1017", true).is_empty());
    }

    #[test]
    fn sampling_defaults_in_deepseeks_ranges() {
        assert!(check_sampling(TEMPERATURE, TOP_P).is_ok());
        assert!(check_sampling(0.0, 1.0).is_ok() && check_sampling(2.0, 1e-3).is_ok());
        for (t, p) in [(-0.1, 0.95), (2.5, 0.95), (1.0, 0.0), (1.0, 1.5), (f32::NAN, 0.95), (1.0, f32::NAN)] {
            assert!(check_sampling(t, p).is_err(), "{t} {p}");
        }
    }

    #[test]
    fn thinking_flags() {
        assert!(default_thinking(&args("dsfront serve --thinking")));
        assert!(!default_thinking(&args("dsfront serve --no-thinking")));
        assert!(default_thinking(&args("dsfront serve --no-thinking --thinking")), "the later flag wins");
        assert!(!default_thinking(&args("dsfront serve --thinking --no-thinking --model-name m")));
    }
}
