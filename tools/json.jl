include(joinpath(@__DIR__, "..", "src", "json.jl"))

# Stream nested reports and packed states without building strings for each subtree.
function write_json_value(io::IO, value)
 if value === nothing || (value isa AbstractFloat && !isfinite(value))
  write(io, "null")
 elseif value isa Integer
  write_json_integer(io, value)
 elseif value isa AbstractFloat
  print(io, value)
 elseif value isa AbstractString
  write(io, '"')
  for c in value
   if c == '"' || c == '\\'
    write(io, '\\', c)
   elseif c == '\n'
    write(io, "\\n")
   elseif c == '\r'
    write(io, "\\r")
   elseif c == '\t'
    write(io, "\\t")
   elseif UInt32(c) < 0x20
    write(io, "\\u", string(UInt32(c); base=16, pad=4))
   else
    write(io, c)
   end
  end
  write(io, '"')
 elseif value isa Union{AbstractDict,NamedTuple}
  write(io, '{')
  for (i, (key, item)) in enumerate(pairs(value))
   i == 1 || write(io, ',')
   write_json_value(io, String(key))
   write(io, ':')
   write_json_value(io, item)
  end
  write(io, '}')
 elseif value isa Union{AbstractVector,Tuple}
  write(io, '[')
  for (i, item) in enumerate(value)
   i == 1 || write(io, ',')
   write_json_value(io, item)
  end
  write(io, ']')
 else
  throw(ArgumentError("unsupported JSON value: $(typeof(value))"))
 end
 return nothing
end

json_value(value) = sprint(write_json_value, value)
read_json(path) = read_artifact(io -> parse_json_object(read(io, String)), path)

# Write beside the target and publish only after both producer and compressor
# succeed. The child process needs the OS pipe, not a Julia IOBuffer.
function with_compressed_log(f::Function, path)
 return mktemp(dirname(path)) do tmp, file
  result = open(`zstd -q -4 --check -c`, "w", file) do compressor
   f(compressor.in)
  end
  close(file)
  mv(tmp, path)
  result
 end
end

function write_artifact(f::Function, path)
 endswith(path, ".zst") || return open(f, path, "w")
 return with_compressed_log(path) do pipe
  Base.buffer_writes(pipe, 128 * 1024)
  result = f(pipe)
  flush(pipe)
  result
 end
end

# Native server logs have to remain ordinary files while the server is alive.
function pack_log(path)
 isfile(path) && filesize(path) > 0 || return
 target = path * ".zst"
 write_artifact(target) do io
  open(input -> write(io, input), path)
 end
 rm(path)
 return target
end

function write_json(path, value)
 write_artifact(path) do io
  write_json_value(io, value)
  write(io, '\n')
 end
end

# Engine stdout contains human diagnostics alongside typed JSON events.
function child_json_object(line::AbstractString)
 startswith(lstrip(line), '{') || return nothing
 try
  object = parse_json_object(line)
  return get(object, "type", nothing) isa AbstractString ? object : nothing
 catch err
  err isa Union{ArgumentError,BoundsError,OverflowError} || rethrow()
  return nothing
 end
end
