# Stdlib-only JSON parser shared by the rollout coordinator and offline corpus reader.
# It accepts objects, arrays, strings, numbers, booleans and null.
mutable struct JsonCursor
 text::String
 index::Int
end
function json_skip!(cursor::JsonCursor)
 while cursor.index <= lastindex(cursor.text) && cursor.text[cursor.index] in (' ', '\t', '\r', '\n')
  cursor.index = nextind(cursor.text, cursor.index)
 end
end
function json_hex_word!(cursor::JsonCursor)
 start = cursor.index
 for _ in 1:4
  cursor.index <= lastindex(cursor.text) && isxdigit(cursor.text[cursor.index]) ||
   throw(ArgumentError("invalid Unicode escape"))
  cursor.index = nextind(cursor.text, cursor.index)
 end
 return parse(Int, SubString(cursor.text, start, prevind(cursor.text, cursor.index)); base=16)
end
function json_string!(cursor::JsonCursor)
 cursor.text[cursor.index] == '"' || throw(ArgumentError("expected JSON string"))
 cursor.index = nextind(cursor.text, cursor.index)
 output = IOBuffer()
 while cursor.index <= lastindex(cursor.text)
  character = cursor.text[cursor.index]
  cursor.index = nextind(cursor.text, cursor.index)
  character == '"' && return String(take!(output))
  if character == '\\'
   cursor.index > lastindex(cursor.text) && throw(ArgumentError("unterminated escape"))
   escape = cursor.text[cursor.index]
   cursor.index = nextind(cursor.text, cursor.index)
   if escape in ('"', '\\', '/')
    write(output, escape)
   elseif escape == 'b'
    write(output, '\b')
   elseif escape == 'f'
    write(output, '\f')
   elseif escape == 'n'
    write(output, '\n')
   elseif escape == 'r'
    write(output, '\r')
   elseif escape == 't'
    write(output, '\t')
   elseif escape == 'u'
    code = json_hex_word!(cursor)
    if 0xd800 <= code <= 0xdbff
     startswith(SubString(cursor.text, cursor.index), "\\u") ||
      throw(ArgumentError("missing low surrogate"))
     cursor.index += 2
     low = json_hex_word!(cursor)
     0xdc00 <= low <= 0xdfff || throw(ArgumentError("invalid low surrogate"))
     code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00)
    elseif 0xdc00 <= code <= 0xdfff
     throw(ArgumentError("unpaired low surrogate"))
    end
    write(output, Char(code))
   else
    throw(ArgumentError("invalid JSON escape"))
   end
  elseif UInt32(character) < 0x20
   throw(ArgumentError("control character in JSON string"))
  else
   write(output, character)
  end
 end
 throw(ArgumentError("unterminated JSON string"))
end
function json_literal!(cursor::JsonCursor, literal::String, value)
 startswith(SubString(cursor.text, cursor.index), literal) || throw(ArgumentError("invalid JSON literal"))
 for _ in literal
  cursor.index = nextind(cursor.text, cursor.index)
 end
 return value
end
function json_value!(cursor::JsonCursor)
 json_skip!(cursor)
 cursor.index > lastindex(cursor.text) && throw(ArgumentError("missing JSON value"))
 character = cursor.text[cursor.index]
 character == '"' && return json_string!(cursor)
 character == '{' && return json_object!(cursor)
 character == '[' && return json_array!(cursor)
 character == 't' && return json_literal!(cursor, "true", true)
 character == 'f' && return json_literal!(cursor, "false", false)
 character == 'n' && return json_literal!(cursor, "null", nothing)
 start = cursor.index
 while cursor.index <= lastindex(cursor.text) && !(cursor.text[cursor.index] in (' ', '\t', '\r', '\n', ',', ']', '}'))
  cursor.index = nextind(cursor.text, cursor.index)
 end
 token = SubString(cursor.text, start, prevind(cursor.text, cursor.index))
 occursin(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$", token) || throw(ArgumentError("invalid JSON number"))
 return occursin(r"[.eE]", token) ? parse(Float64, token) : parse(Int, token)
end
function json_array!(cursor::JsonCursor)
 cursor.index = nextind(cursor.text, cursor.index)
 values = Any[]
 json_skip!(cursor)
 cursor.index <= lastindex(cursor.text) && cursor.text[cursor.index] == ']' && (cursor.index = nextind(cursor.text, cursor.index); return values)
 while true
  push!(values, json_value!(cursor))
  json_skip!(cursor)
  cursor.index <= lastindex(cursor.text) || throw(ArgumentError("unterminated JSON array"))
  cursor.text[cursor.index] == ']' && (cursor.index = nextind(cursor.text, cursor.index); return values)
  cursor.text[cursor.index] == ',' || throw(ArgumentError("expected JSON array separator"))
  cursor.index = nextind(cursor.text, cursor.index)
 end
end
function json_object!(cursor::JsonCursor)
 cursor.index = nextind(cursor.text, cursor.index)
 object = Dict{String,Any}()
 json_skip!(cursor)
 cursor.index <= lastindex(cursor.text) && cursor.text[cursor.index] == '}' && (cursor.index = nextind(cursor.text, cursor.index); return object)
 while true
  json_skip!(cursor)
  key = json_string!(cursor)
  json_skip!(cursor)
  cursor.index <= lastindex(cursor.text) && cursor.text[cursor.index] == ':' || throw(ArgumentError("expected JSON object colon"))
  cursor.index = nextind(cursor.text, cursor.index)
  object[key] = json_value!(cursor)
  json_skip!(cursor)
  cursor.index <= lastindex(cursor.text) || throw(ArgumentError("unterminated JSON object"))
  cursor.text[cursor.index] == '}' && (cursor.index = nextind(cursor.text, cursor.index); return object)
  cursor.text[cursor.index] == ',' || throw(ArgumentError("expected JSON object separator"))
  cursor.index = nextind(cursor.text, cursor.index)
 end
end
function parse_json_object(line::AbstractString)
 cursor = JsonCursor(String(line), firstindex(line))
 json_skip!(cursor)
 cursor.index <= lastindex(cursor.text) && cursor.text[cursor.index] == '{' || throw(ArgumentError("JSON line is not an object"))
 object = json_object!(cursor)
 json_skip!(cursor)
 cursor.index > lastindex(cursor.text) || throw(ArgumentError("trailing JSON data"))
 return object
end
