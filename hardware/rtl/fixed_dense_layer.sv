
`timescale 1ns/1ps

module fixed_dense_layer #(
    parameter integer INPUT_SIZE = 256,
    parameter integer OUTPUT_SIZE = 128,
    parameter integer INPUT_ADDR_WIDTH =
        (INPUT_SIZE > 1) ? $clog2(INPUT_SIZE) : 1,
    parameter integer OUTPUT_ADDR_WIDTH =
        (OUTPUT_SIZE > 1) ? $clog2(OUTPUT_SIZE) : 1,
    parameter integer WEIGHT_COUNT = INPUT_SIZE * OUTPUT_SIZE,
    parameter integer WEIGHT_ADDR_WIDTH =
        (WEIGHT_COUNT > 1) ? $clog2(WEIGHT_COUNT) : 1,
    parameter integer RELU_ENABLE = 1
) (
    input  logic clk,
    input  logic reset,
    input  logic start,

    // Input activation memory loading.
    input  logic input_load_valid,
    input  logic [INPUT_ADDR_WIDTH-1:0] input_load_address,
    input  logic signed [11:0] input_load_value,

    // Weight memory loading.
    input  logic weight_load_valid,
    input  logic [WEIGHT_ADDR_WIDTH-1:0] weight_load_address,
    input  logic signed [11:0] weight_load_value,

    // Bias memory loading.
    input  logic bias_load_valid,
    input  logic [OUTPUT_ADDR_WIDTH-1:0] bias_load_address,
    input  logic signed [31:0] bias_load_value,

    output logic load_ready,

    // Synchronous output activation read.
    input  logic [OUTPUT_ADDR_WIDTH-1:0] output_read_address,
    output logic signed [11:0] output_read_value,

    output logic busy,
    output logic done,
    output logic accumulator_saturated,
    output logic output_saturated
);

    typedef enum logic [2:0] {
        IDLE,
        LOAD_BIAS,
        START_NEURON,
        READ_PAIR,
        FEED_PAIR,
        WAIT_NEURON,
        FINISH
    } state_t;

    state_t state;

    logic signed [11:0] input_memory [0:INPUT_SIZE-1];
    logic signed [11:0] weight_memory [0:WEIGHT_COUNT-1];
    logic signed [31:0] bias_memory [0:OUTPUT_SIZE-1];
    logic signed [11:0] output_memory [0:OUTPUT_SIZE-1];

    logic [INPUT_ADDR_WIDTH-1:0] input_index;
    logic [OUTPUT_ADDR_WIDTH-1:0] output_index;

    integer weight_read_address;

    logic signed [11:0] pair_input_value;
    logic signed [11:0] pair_weight_value;
    logic signed [31:0] selected_bias;

    logic neuron_start;
    logic neuron_input_valid;
    logic neuron_input_last;

    logic signed [11:0] neuron_output_value;
    logic neuron_busy;
    logic neuron_output_valid;
    logic neuron_accumulator_saturated;
    logic neuron_output_saturated;

    integer clear_index;

    always_comb begin
        busy = (state != IDLE);
        load_ready = (state == IDLE) && !start;

        weight_read_address =
            (input_index * OUTPUT_SIZE) + output_index;

        neuron_start = (state == START_NEURON);
        neuron_input_valid = (state == FEED_PAIR);
        neuron_input_last =
            (state == FEED_PAIR) &&
            (input_index == INPUT_SIZE - 1);

    end

    // One fixed-point neuron is reused for every output.
    fixed_neuron neuron (
        .clk(clk),
        .reset(reset),
        .start(neuron_start),
        .bias(selected_bias),
        .relu_enable(RELU_ENABLE != 0),
        .input_valid(neuron_input_valid),
        .input_last(neuron_input_last),
        .input_value(pair_input_value),
        .weight_value(pair_weight_value),
        .busy(neuron_busy),
        .output_valid(neuron_output_valid),
        .output_value(neuron_output_value),
        .accumulator_saturated(neuron_accumulator_saturated),
        .output_saturated(neuron_output_saturated)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            state <= IDLE;

            input_index <= 0;
            output_index <= 0;

            pair_input_value <= 0;
            pair_weight_value <= 0;
            selected_bias <= 0;

            output_read_value <= 0;

            done <= 0;
            accumulator_saturated <= 0;
            output_saturated <= 0;
        end else begin
            done <= 0;

            // Load input and trained parameters while idle.
            if (load_ready) begin
                if (input_load_valid &&
                    input_load_address < INPUT_SIZE)
                    input_memory[input_load_address] <= input_load_value;

                if (weight_load_valid &&
                    weight_load_address < WEIGHT_COUNT)
                    weight_memory[weight_load_address] <= weight_load_value;

                if (bias_load_valid &&
                    bias_load_address < OUTPUT_SIZE)
                    bias_memory[bias_load_address] <= bias_load_value;
            end

            // Synchronous output memory read.
            if (output_read_address < OUTPUT_SIZE)
                output_read_value <= output_memory[output_read_address];
            else
                output_read_value <= 0;

            case (state)

                IDLE: begin
                    if (start) begin
                        input_index <= 0;
                        output_index <= 0;

                        accumulator_saturated <= 0;
                        output_saturated <= 0;

                        state <= LOAD_BIAS;
                    end
                end

                // Read the bias for the current output neuron.
                LOAD_BIAS: begin
                    selected_bias <= bias_memory[output_index];
                    state <= START_NEURON;
                end

                START_NEURON: begin
                    input_index <= 0;
                    state <= READ_PAIR;
                end

                // Synchronously read one input and weight pair.
                READ_PAIR: begin
                    pair_input_value <= input_memory[input_index];
                    pair_weight_value <= weight_memory[weight_read_address];
                    state <= FEED_PAIR;
                end

                // Send the registered pair to the neuron.
                FEED_PAIR: begin
                    if (input_index == INPUT_SIZE - 1) begin
                        state <= WAIT_NEURON;
                    end else begin
                        input_index <= input_index + 1'b1;
                        state <= READ_PAIR;
                    end
                end

                // Store the finished neuron result.
                WAIT_NEURON: begin
                    if (neuron_output_valid) begin
                        output_memory[output_index] <= neuron_output_value;

                        if (neuron_accumulator_saturated)
                            accumulator_saturated <= 1;

                        if (neuron_output_saturated)
                            output_saturated <= 1;

                        if (output_index == OUTPUT_SIZE - 1) begin
                            state <= FINISH;
                        end else begin
                            output_index <= output_index + 1'b1;
                            state <= LOAD_BIAS;
                        end
                    end
                end

                FINISH: begin
                    done <= 1;
                    state <= IDLE;
                end

                default: begin
                    state <= IDLE;
                end

            endcase
        end
    end

endmodule
