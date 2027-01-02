require "queryflow-engine"
require "./distance"

module QueryFlow
  module Vector
    # Registers all vectorized SQL embedding & similarity functions on `session`:
    # - `cosine_distance(vec_a, vec_b)` -> `Float64`
    # - `l2_distance(vec_a, vec_b)` -> `Float64`
    # - `dot_product(vec_a, vec_b)` -> `Float64`
    # - `l1_distance(vec_a, vec_b)` -> `Float64`
    # - `hamming_distance(vec_a, vec_b)` -> `Float64`
    # - `chebyshev_distance(vec_a, vec_b)` -> `Float64`
    # - `vector_normalize(vec)` -> `List(Float32)`
    # - `vector_norm(vec)` -> `Float64`
    # - `vector_dims(vec)` -> `Int64`
    #
    # Every function accepts `Arrow::ListArray` (`Float32` / `Float64` / `Int32` / `Int64`),
    # JSON/bracket string-encoded vectors in `Arrow::Utf8ViewArray`, and broadcast
    # `Arrow::ConstantArray` literals.
    #
    # ```
    # session = QueryFlow::Session.new
    # QueryFlow::Vector.register_all(session)
    # batches = session.collect(session.sql("SELECT l2_distance('[0, 0]', '[3, 4]')"))
    # batches.each(&.release)
    # ```
    def self.register_all(session : Session) : Nil
      register_binary_metric(session, "cosine_distance") do |a, b|
        Vector.cosine_distance(a, b)
      end

      register_binary_metric(session, "l2_distance") do |a, b|
        Vector.l2_distance(a, b)
      end

      register_binary_metric(session, "dot_product") do |a, b|
        Vector.dot_product(a, b)
      end

      register_binary_metric(session, "l1_distance") do |a, b|
        Vector.l1_distance(a, b)
      end

      register_binary_metric(session, "hamming_distance") do |a, b|
        Vector.hamming_distance(a, b)
      end

      register_binary_metric(session, "chebyshev_distance") do |a, b|
        Vector.chebyshev_distance(a, b)
      end

      session.register_udf("vector_normalize", Arrow::DataType.list(Arrow::DataType.float32)) do |args, pool|
        raise ArgumentError.new("vector_normalize expects 1 argument, got #{args.size}") unless args.size == 1
        reader = VectorColumnReader.new(args[0])
        len = reader.length
        list_builder = Arrow::ListArrayBuilder.new(len, pool: pool)
        val_builder = Arrow::PrimitiveArrayBuilder(Float32).new(len * 4, pool: pool)
        begin
          len.times do |i|
            if vec = reader.at?(i)
              normed = Vector.normalize(vec)
              normed.each { |v| val_builder.append(v) }
              list_builder.append_list(normed.size)
            else
              list_builder.append_null
            end
          end
          values = val_builder.finish
          begin
            list_builder.finish(values)
          rescue ex
            values.release
            raise ex
          end
        rescue ex
          list_builder.release
          val_builder.release
          raise ex
        end
      end

      session.register_udf("vector_norm", Arrow::DataType.float64) do |args, pool|
        raise ArgumentError.new("vector_norm expects 1 argument, got #{args.size}") unless args.size == 1
        reader = VectorColumnReader.new(args[0])
        len = reader.length
        builder = Arrow::PrimitiveArrayBuilder(Float64).new(len, pool: pool)
        begin
          len.times do |i|
            if vec = reader.at?(i)
              builder.append(Vector.norm(vec))
            else
              builder.append_null
            end
          end
          builder.finish
        rescue ex
          builder.release
          raise ex
        end
      end

      session.register_udf("vector_dims", Arrow::DataType.int64) do |args, pool|
        raise ArgumentError.new("vector_dims expects 1 argument, got #{args.size}") unless args.size == 1
        reader = VectorColumnReader.new(args[0])
        len = reader.length
        builder = Arrow::PrimitiveArrayBuilder(Int64).new(len, pool: pool)
        begin
          len.times do |i|
            if dims = reader.dims_at?(i)
              builder.append(dims)
            else
              builder.append_null
            end
          end
          builder.finish
        rescue ex
          builder.release
          raise ex
        end
      end
    end

    # Registers a two-argument `Float64` vector similarity/distance UDF named `name` on `session`.
    private def self.register_binary_metric(
      session : Session,
      name : String,
      &op : VectorSlice, VectorSlice -> Float64
    ) : Nil
      session.register_udf(name, Arrow::DataType.float64) do |args, pool|
        raise ArgumentError.new("#{name} expects 2 arguments, got #{args.size}") unless args.size == 2
        left_arr = args[0]
        right_arr = args[1]
        len = left_arr.length
        unless right_arr.length == len
          raise ArgumentError.new("#{name} argument lengths differ: #{len} vs #{right_arr.length}")
        end

        left = VectorColumnReader.new(left_arr)
        right = VectorColumnReader.new(right_arr)
        builder = Arrow::PrimitiveArrayBuilder(Float64).new(len, pool: pool)
        begin
          len.times do |i|
            va = left.at?(i)
            vb = right.at?(i)
            if va.nil? || vb.nil?
              builder.append_null
            else
              builder.append(op.call(va, vb))
            end
          end
          builder.finish
        rescue ex
          builder.release
          raise ex
        end
      end
    end
  end
end
