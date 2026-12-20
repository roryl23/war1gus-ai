# W1RP: five little-endian UInt32s, then G (first sample of a game) or S
# (continuation) records and a mandatory E terminator. Records contain a UInt32
# word count, UInt16 selection, three UInt16 byte-prefixed UTF-8 labels and the
# original little-endian UInt32 state. No model features or Julia object layout
# are part of the format.
const REPLAY_VERSION = 1
const _REPLAY_HEADER = (0x50523157, UInt32(REPLAY_VERSION), STATE_VERSION,
 UInt32(CATALOG_VERSION), UInt32(REWARD_VERSION))

function _write_replay_sample(io, sample, new_game)
 state = sample.observation
 count = STATE_HEADER_WORDS + ENTITY_WORDS * length(state.entities) +
  CANDIDATE_WORDS * length(state.candidates)
 write(io, new_game ? UInt8('G') : UInt8('S'), htol(UInt32(count)), htol(UInt16(sample.selected)))
 for label in (sample.stage, sample.command_verb, sample.command_identity)
  ncodeunits(label) <= typemax(UInt16) && isvalid(label) ||
   throw(ArgumentError("invalid or oversized replay label"))
  write(io, htol(UInt16(ncodeunits(label))), label)
 end
 # These records contain only fixed UInt32 tuples. On little-endian hosts
 # send the contiguous arrays directly rather than writing one word at a time.
 if Base.ENDIAN_BOM == 0x04030201
  write(io, Ref(state.header), state.entities, state.candidates)
 else
  for word in state.header
   write(io, htol(word))
  end
  for records in (state.entities, state.candidates), record in records, word in record.words
   write(io, htol(word))
  end
 end
end

function _read_replay_label(io)
 size = ltoh(read(io, UInt16))
 iszero(size) && return ""
 label = String(read!(io, Vector{UInt8}(undef, size)))
 isvalid(label) || throw(ArgumentError("invalid UTF-8 replay label"))
 return label
end

function _read_replay(f, io)
 for expected in _REPLAY_HEADER
  ltoh(read(io, UInt32)) == expected || throw(ArgumentError("incompatible replay header"))
 end
 words = UInt32[]
 first = true
 while true
  tag = read(io, UInt8)
  if tag == UInt8('E')
   first && throw(ArgumentError("empty replay"))
   eof(io) || throw(ArgumentError("trailing data after replay terminator"))
   return nothing
  end
  new_game = tag == UInt8('G')
  new_game || (!first && tag == UInt8('S')) || throw(ArgumentError("invalid replay record tag"))
  count = ltoh(read(io, UInt32))
  STATE_HEADER_WORDS <= count <= MAX_STATE_WORDS || throw(ArgumentError("invalid replay state length"))
  selected = Int(ltoh(read(io, UInt16)))
  stage = _read_replay_label(io)
  command_verb = _read_replay_label(io)
  command_identity = _read_replay_label(io)
  read!(io, resize!(words, count))
  Base.ENDIAN_BOM == 0x04030201 || map!(ltoh, words, words)
  observation = parse_state(words)
  selected < length(observation.candidates) || throw(ArgumentError("replay selection outside its catalog"))
  f((; observation, selected, stage, command_verb, command_identity), new_game)
  first = false
 end
end

function _foreach_demonstration(f, path)
 read_artifact(path) do io
  endswith(path, ".w1replay.zst") && return _read_replay(f, io)
  first = true
  for (index, line) in enumerate(eachline(io))
   sample = _demonstration_record(line, index)
   isnothing(sample) && continue
   f(sample, first)
   first = false
  end
  first && throw(ArgumentError("no war1gus-ai.demonstration records in $path"))
 end
end

"""Cache ordered demonstration games without thinning Waits or materializing the corpus."""
function write_replay(sources::AbstractVector{<:AbstractString}, destination::AbstractString)
 isempty(sources) && throw(ArgumentError("no demonstration sources"))
 endswith(destination, ".w1replay.zst") || throw(ArgumentError("expected a .w1replay.zst destination"))
 (ispath(destination) || islink(destination)) && throw(ArgumentError("replay already exists: $destination"))
 return mktemp(dirname(abspath(destination))) do tmp, file
  games, samples = Ref(0), Ref(0)
  open(`zstd -q -4 --check -c`, "w", file) do compressor
   pipe = compressor.in
   Base.buffer_writes(pipe, 128 * 1024)
   for word in _REPLAY_HEADER
    write(pipe, htol(word))
   end
   for path in sources
    _foreach_demonstration(path) do sample, new_game
     _write_replay_sample(pipe, sample, new_game)
     games[] += new_game
     samples[] += 1
    end
   end
   write(pipe, UInt8('E'))
   flush(pipe)
  end
  close(file)
  # Unlike a check followed by rename, link fails if another writer won the race.
  hardlink(tmp, destination)
  return (version=REPLAY_VERSION, games=games[], samples=samples[])
 end
end
