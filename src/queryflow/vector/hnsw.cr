require "queryflow-engine"
require "hnsw"
require "./distance"

module QueryFlow
  module Vector
    # Multi-layer HNSW approximate nearest-neighbor index delegated to `::Hnsw::Index`.
    alias HnswIndex = ::Hnsw::Index

    # `TableProvider` wrapping an `HnswIndex` + query vector + `k` (with optional
    # predicate `filter` and string metadata columns), exposing HNSW nearest-neighbor
    # results directly as a SQL-queryable / joinable table.
    #
    # Default schema: `(doc_id: Int64, distance: Float64[, meta_col: Utf8View?, ...])`.
    #
    # ```
    # table = QueryFlow::Vector::VectorSearchTable.new(
    #   index,
    #   [1.0_f32, 0.0_f32, 0.0_f32],
    #   k: 10,
    #   metadata: {"title" => {1_i64 => "Intro to QueryFlow"}},
    # )
    # session.register_table("nearest", table)
    # ```
    class VectorSearchTable
      include TableProvider

      # Underlying HNSW index searched on scan.
      getter index : HnswIndex
      # Query vector used for nearest-neighbor search.
      getter query : Array(Float32)
      # Maximum number of nearest neighbors to return.
      getter k : Int32
      # Optional HNSW search expansion factor (`efSearch`) override.
      getter ef : Int32?
      # Output column name for document IDs (default `"doc_id"`).
      getter id_column : String
      # Output column name for computed distances (default `"distance"`).
      getter distance_column : String
      # Arrow output schema for this table.
      getter schema : Arrow::Schema
      # Optional document-ID predicate filter applied during HNSW traversal.
      getter filter : Proc(Int64, Bool)?

      @metadata_names : Array(String)
      @metadata_maps : Array(Hash(Int64, String))

      # Creates a SQL-queryable table provider executing a top-`k` search against `index`
      # for `query`, optionally enriching results with string `metadata` lookup columns
      # and filtering candidate IDs via `filter`.
      def initialize(
        @index : HnswIndex,
        query : Array(Float32) | Slice(Float32),
        @k : Int32,
        @ef : Int32? = nil,
        @id_column : String = "doc_id",
        @distance_column : String = "distance",
        metadata : Hash(String, Hash(Int64, String))? = nil,
        @filter : Proc(Int64, Bool)? = nil,
      )
        raise ArgumentError.new("VectorSearchTable k must be >= 0, got #{@k}") if @k < 0
        @query = query.is_a?(Array(Float32)) ? query.dup : query.to_a

        fields = [
          Arrow::Field.new(@id_column, Arrow::DataType.int64, nullable: false),
          Arrow::Field.new(@distance_column, Arrow::DataType.float64, nullable: false),
        ]

        @metadata_names = [] of String
        @metadata_maps = [] of Hash(Int64, String)
        if meta = metadata
          meta.each do |col_name, lookup|
            @metadata_names << col_name
            @metadata_maps << lookup
            fields << Arrow::Field.new(col_name, Arrow::DataType.utf8_view, nullable: true)
          end
        end

        @schema = Arrow::Schema.new(fields)
      end

      # Returns `Boundedness::Bounded` because a top-`k` search produces a finite result set.
      def boundedness : Boundedness
        Boundedness::Bounded
      end

      # Plans a physical `VectorSearchExec` scan with optional column `projection` and row limit `fetch`.
      def scan(
        projection : Array(Int32)?,
        filters : Array(LogicalExpr),
        fetch : Int64?,
      ) : ExecutionPlan
        VectorSearchExec.new(
          @index,
          @query,
          @k,
          @ef,
          @schema,
          @metadata_maps,
          projection,
          fetch,
          @filter
        )
      end

      # Physical execution plan for `VectorSearchTable`.
      class VectorSearchExec < ExecutionPlan
        # Projected output Arrow schema produced by this execution plan.
        getter schema : Arrow::Schema
        # Optional column projection indices applied to the full table schema.
        getter projection : Array(Int32)?
        # Optional pushed-down row limit applied alongside `k`.
        getter fetch : Int64?

        @index : HnswIndex
        @query : Array(Float32)
        @k : Int32
        @ef : Int32?
        @full_schema : Arrow::Schema
        @metadata_maps : Array(Hash(Int64, String))
        @filter : Proc(Int64, Bool)?

        # Creates a physical scan plan for executing the HNSW top-`k` search.
        def initialize(
          @index : HnswIndex,
          @query : Array(Float32),
          @k : Int32,
          @ef : Int32?,
          @full_schema : Arrow::Schema,
          @metadata_maps : Array(Hash(Int64, String)),
          @projection : Array(Int32)? = nil,
          @fetch : Int64? = nil,
          @filter : Proc(Int64, Bool)? = nil,
        )
          @schema = if proj = @projection
                      @full_schema.project(proj)
                    else
                      @full_schema
                    end
        end

        # Returns `Boundedness::Bounded`.
        def boundedness : Boundedness
          Boundedness::Bounded
        end

        # Returns an empty array because `VectorSearchExec` is a leaf scan operator.
        def children : Array(ExecutionPlan)
          [] of ExecutionPlan
        end

        # Executes partition `0` and returns a `RecordBatchStream` emitting the top-`k` matches.
        def execute(partition : Int32, context : TaskContext) : RecordBatchStream
          unless partition == 0
            raise ArgumentError.new("VectorSearchExec only has 1 partition, got #{partition}")
          end
          VectorSearchStream.new(
            @index,
            @query,
            @k,
            @ef,
            @schema,
            @full_schema,
            @metadata_maps,
            @projection,
            @fetch,
            @filter,
            context.memory_pool,
            context.cancellation
          )
        end

        # Writes a human-readable `EXPLAIN` description of this vector scan to `io`.
        def describe(io : IO, indent : Int32 = 0) : Nil
          parts = ["VectorSearchExec: k=#{@k} metric=#{@index.metric}"]
          parts << "filtered=true" if @filter
          if proj = @projection
            parts << "projection=[#{proj.join(", ")}]"
          end
          if f = @fetch
            parts << "fetch=#{f}"
          end
          write_line(io, indent, parts.join(' '))
        end
      end

      # Single-partition `RecordBatchStream` that executes the HNSW top-`k` search on first
      # pull and yields one `Arrow::RecordBatch`, `Watermark::MAX`, and `EndOfStream`.
      private class VectorSearchStream < RecordBatchStream
        # Projected output Arrow schema emitted by this stream.
        getter schema : Arrow::Schema

        @index : HnswIndex
        @query : Array(Float32)
        @k : Int32
        @ef : Int32?
        @full_schema : Arrow::Schema
        @metadata_maps : Array(Hash(Int64, String))
        @projection : Array(Int32)?
        @fetch : Int64?
        @filter : Proc(Int64, Bool)?
        @pool : Arrow::MemoryPool
        @cancellation : CancellationToken
        @state : Int32 = 0

        # Creates a `VectorSearchStream` with the index, query vector, search parameters,
        # optional projection/fetch/filter pushdown, memory pool, and cancellation token.
        def initialize(
          @index : HnswIndex,
          @query : Array(Float32),
          @k : Int32,
          @ef : Int32?,
          @schema : Arrow::Schema,
          @full_schema : Arrow::Schema,
          @metadata_maps : Array(Hash(Int64, String)),
          @projection : Array(Int32)?,
          @fetch : Int64?,
          @filter : Proc(Int64, Bool)?,
          @pool : Arrow::MemoryPool,
          @cancellation : CancellationToken,
        )
        end

        # Advances the stream state machine, emitting the nearest-neighbor batch, then
        # `Watermark::MAX`, and finally `EndOfStream`.
        def next_message : StreamMessage
          return EndOfStream.new if @state >= 2 || @cancellation.cancelled?

          if @state == 0
            @state = 1
            effective_k = if f = @fetch
                            Math.min(@k, Math.max(0_i64, f).to_i32)
                          else
                            @k
                          end
            hits = if flt = @filter
                     @index.search(@query, effective_k, @ef) { |id| flt.call(id) }
                   else
                     @index.search(@query, effective_k, @ef)
                   end
            unless hits.empty?
              return build_batch(hits)
            end
          end

          if @state == 1
            @state = 2
            return Watermark::MAX
          end

          EndOfStream.new
        end

        # Marks this stream as exhausted so subsequent `#next_message` calls return `EndOfStream`.
        def close : Nil
          @state = 2
        end

        # Materializes `(doc_id, distance)` matches and optional metadata lookup columns into
        # an off-GC `Arrow::RecordBatch` respecting `@projection`.
        private def build_batch(hits : Array({Int64, Float64})) : Arrow::RecordBatch
          col_indices = @projection || Array(Int32).new(@full_schema.size) { |i| i }
          columns = Array(Arrow::ColumnArray).new(col_indices.size)
          n = hits.size

          begin
            col_indices.each do |col_idx|
              case col_idx
              when 0
                builder = Arrow::PrimitiveArrayBuilder(Int64).new(n, pool: @pool)
                begin
                  hits.each { |id, _| builder.append(id) }
                  columns << builder.finish
                rescue ex
                  builder.release
                  raise ex
                end
              when 1
                builder = Arrow::PrimitiveArrayBuilder(Float64).new(n, pool: @pool)
                begin
                  hits.each { |_, dist| builder.append(dist) }
                  columns << builder.finish
                rescue ex
                  builder.release
                  raise ex
                end
              else
                meta_map = @metadata_maps[col_idx - 2]
                builder = Arrow::Utf8ViewArrayBuilder.new(n, pool: @pool)
                begin
                  hits.each { |id, _| builder.append_nullable(meta_map[id]?) }
                  columns << builder.finish
                rescue ex
                  builder.release
                  raise ex
                end
              end
            end

            Arrow::RecordBatch.new(@schema, columns, n)
          rescue ex
            columns.each(&.release)
            raise ex
          end
        end
      end
    end
  end
end
