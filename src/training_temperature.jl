# Shared by the standalone stdlib-only coordinator and the policy runtime.
function read_only_from_environment()::Bool
 value = lowercase(strip(get(ENV, "WAR1GUS_AI_READ_ONLY", "")))
 value in ("", "0", "false", "no", "off") && return false
 value in ("1", "true", "yes", "on") && return true
 throw(ArgumentError("WAR1GUS_AI_READ_ONLY must be a boolean value"))
end

function training_temperature_from_environment()::Union{Nothing,Float32}
 raw = get(ENV, "WAR1GUS_AI_TRAIN_TEMPERATURE", nothing)
 isnothing(raw) && return nothing
 value = tryparse(Float32, strip(raw))
 !isnothing(value) && isfinite(value) && value > 0.0f0 ||
  throw(ArgumentError("WAR1GUS_AI_TRAIN_TEMPERATURE must be a finite positive Float32"))
 return value
end
