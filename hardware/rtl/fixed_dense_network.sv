`timescale 1ns/1ps

module fixed_dense_network (

    input logic clk,
    input logic reset,
    input logic start,

    // Original 256-value input.
    input logic input_load_valid,
    input logic [7:0] input_load_address,
    input logic signed [11:0] input_load_value,
    output logic input_load_ready,

    // Unified trained-parameter loading interface.
    // Layer: 0 = first, 1 = second, 2 = third.
    // is_bias: 0 = weight, 1 = bias.
    input logic parameter_load_valid,
    input logic [1:0] parameter_load_layer,
    input logic parameter_load_is_bias,
    input logic [14:0] parameter_load_address,
    input logic signed [31:0] parameter_load_value,
    output logic parameter_load_ready,

    // Final ten logits.
    input logic [3:0] output_read_address,
    output logic signed [11:0] output_read_value,

    output logic busy,
    output logic done,

    // Aggregate and individual saturation flags.
    output logic accumulator_saturated,
    output logic output_saturated,
    output logic [2:0] layer_accumulator_saturated,
    output logic [2:0] layer_output_saturated
);

    typedef enum logic [3:0] {
        IDLE,
        START_L1,
        WAIT_L1,
        READ_L1,
        WRITE_L1,
        START_L2,
        WAIT_L2,
        READ_L2,
        WRITE_L2,
        START_L3,
        WAIT_L3
    } state_t;

    state_t state;

    logic [7:0] transfer_index;

    // ---------------------------------------------------------
    // Layer control signals
    // ---------------------------------------------------------

    logic l1_start;
    logic l2_start;
    logic l3_start;

    logic l1_input_valid;
    logic l2_input_valid;
    logic l3_input_valid;

    logic l1_weight_valid;
    logic l2_weight_valid;
    logic l3_weight_valid;

    logic l1_bias_valid;
    logic l2_bias_valid;
    logic l3_bias_valid;

    wire l1_load_ready;
    wire l2_load_ready;
    wire l3_load_ready;

    wire l1_busy;
    wire l2_busy;
    wire l3_busy;

    wire l1_done;
    wire l2_done;
    wire l3_done;

    wire l1_acc_saturated;
    wire l2_acc_saturated;
    wire l3_acc_saturated;

    wire l1_out_saturated;
    wire l2_out_saturated;
    wire l3_out_saturated;

    // ---------------------------------------------------------
    // Layer 1 interface: 256 -> 128
    // ---------------------------------------------------------

    logic [6:0] l1_output_address;
    wire signed [11:0] l1_output_value;

    fixed_dense_layer #(
        .INPUT_SIZE(256),
        .OUTPUT_SIZE(128),
        .RELU_ENABLE(1)
    ) layer1 (
        .clk(clk),
        .reset(reset),
        .start(l1_start),

        .input_load_valid(l1_input_valid),
        .input_load_address(input_load_address),
        .input_load_value(input_load_value),

        .weight_load_valid(l1_weight_valid),
        .weight_load_address(parameter_load_address),
        .weight_load_value(parameter_load_value[11:0]),

        .bias_load_valid(l1_bias_valid),
        .bias_load_address(parameter_load_address[6:0]),
        .bias_load_value(parameter_load_value),

        .load_ready(l1_load_ready),

        .output_read_address(l1_output_address),
        .output_read_value(l1_output_value),

        .busy(l1_busy),
        .done(l1_done),
        .accumulator_saturated(l1_acc_saturated),
        .output_saturated(l1_out_saturated)
    );

    // ---------------------------------------------------------
    // Layer 2 interface: 128 -> 64
    // ---------------------------------------------------------

    logic [6:0] l2_input_address;
    logic signed [11:0] l2_input_value;

    logic [5:0] l2_output_address;
    wire signed [11:0] l2_output_value;

    fixed_dense_layer #(
        .INPUT_SIZE(128),
        .OUTPUT_SIZE(64),
        .RELU_ENABLE(1)
    ) layer2 (
        .clk(clk),
        .reset(reset),
        .start(l2_start),

        .input_load_valid(l2_input_valid),
        .input_load_address(l2_input_address),
        .input_load_value(l2_input_value),

        .weight_load_valid(l2_weight_valid),
        .weight_load_address(parameter_load_address[12:0]),
        .weight_load_value(parameter_load_value[11:0]),

        .bias_load_valid(l2_bias_valid),
        .bias_load_address(parameter_load_address[5:0]),
        .bias_load_value(parameter_load_value),

        .load_ready(l2_load_ready),

        .output_read_address(l2_output_address),
        .output_read_value(l2_output_value),

        .busy(l2_busy),
        .done(l2_done),
        .accumulator_saturated(l2_acc_saturated),
        .output_saturated(l2_out_saturated)
    );

    // ---------------------------------------------------------
    // Layer 3 interface: 64 -> 10
    // ReLU disabled for final logits.
    // ---------------------------------------------------------

    logic [5:0] l3_input_address;
    logic signed [11:0] l3_input_value;


    fixed_dense_layer #(
        .INPUT_SIZE(64),
        .OUTPUT_SIZE(10),
        .RELU_ENABLE(0)
    ) layer3 (
        .clk(clk),
        .reset(reset),
        .start(l3_start),

        .input_load_valid(l3_input_valid),
        .input_load_address(l3_input_address),
        .input_load_value(l3_input_value),

        .weight_load_valid(l3_weight_valid),
        .weight_load_address(parameter_load_address[9:0]),
        .weight_load_value(parameter_load_value[11:0]),

        .bias_load_valid(l3_bias_valid),
        .bias_load_address(parameter_load_address[3:0]),
        .bias_load_value(parameter_load_value),

        .load_ready(l3_load_ready),

        .output_read_address(output_read_address),
        .output_read_value(output_read_value),

        .busy(l3_busy),
        .done(l3_done),
        .accumulator_saturated(l3_acc_saturated),
        .output_saturated(l3_out_saturated)
    );

    // ---------------------------------------------------------
    // Controller outputs and internal transfer routing
    // ---------------------------------------------------------

    always_comb begin

        busy = (state != IDLE);

        layer_accumulator_saturated = {
            l3_acc_saturated,
            l2_acc_saturated,
            l1_acc_saturated
        };

        layer_output_saturated = {
            l3_out_saturated,
            l2_out_saturated,
            l1_out_saturated
        };

        accumulator_saturated = |layer_accumulator_saturated;
        output_saturated = |layer_output_saturated;

        input_load_ready = 0;
        parameter_load_ready = 0;

        l1_start = (state == START_L1);
        l2_start = (state == START_L2);
        l3_start = (state == START_L3);

        l1_input_valid = 0;
        l2_input_valid = 0;
        l3_input_valid = 0;

        l1_weight_valid = 0;
        l2_weight_valid = 0;
        l3_weight_valid = 0;

        l1_bias_valid = 0;
        l2_bias_valid = 0;
        l3_bias_valid = 0;

        l1_output_address = 0;
        l2_output_address = 0;

        l2_input_address = transfer_index[6:0];
        l2_input_value = l1_output_value;

        l3_input_address = transfer_index[5:0];
        l3_input_value = l2_output_value;

        // External loading is allowed only while the network
        // controller and destination layer are idle.
        if (state == IDLE) begin

            input_load_ready = l1_load_ready;

            case (parameter_load_layer)
                2'd0: parameter_load_ready = l1_load_ready;
                2'd1: parameter_load_ready = l2_load_ready;
                2'd2: parameter_load_ready = l3_load_ready;
                default: parameter_load_ready = 0;
            endcase

            l1_input_valid =
                input_load_valid && input_load_ready;

            if (parameter_load_valid && parameter_load_ready) begin
                case (parameter_load_layer)
                    2'd0: begin
                        if (parameter_load_is_bias)
                            l1_bias_valid = 1;
                        else
                            l1_weight_valid = 1;
                    end

                    2'd1: begin
                        if (parameter_load_is_bias)
                            l2_bias_valid = 1;
                        else
                            l2_weight_valid = 1;
                    end

                    2'd2: begin
                        if (parameter_load_is_bias)
                            l3_bias_valid = 1;
                        else
                            l3_weight_valid = 1;
                    end

                    default: begin
                    end
                endcase
            end
        end

        // Synchronous layer 1 output read.
        if (state == READ_L1)
            l1_output_address = transfer_index[6:0];

        // Transfer the registered layer 1 result into layer 2.
        if (state == WRITE_L1 && l2_load_ready)
            l2_input_valid = 1;

        // Synchronous layer 2 output read.
        if (state == READ_L2)
            l2_output_address = transfer_index[5:0];

        // Transfer the registered layer 2 result into layer 3.
        if (state == WRITE_L2 && l3_load_ready)
            l3_input_valid = 1;

    end

    // ---------------------------------------------------------
    // Main FSM
    // ---------------------------------------------------------

    always_ff @(posedge clk) begin

        if (reset) begin
            state <= IDLE;
            transfer_index <= 0;
            done <= 0;
        end else begin

            done <= 0;

            case (state)

                IDLE: begin
                    if (start) begin
                        transfer_index <= 0;
                        state <= START_L1;
                    end
                end

                START_L1: begin
                    state <= WAIT_L1;
                end

                WAIT_L1: begin
                    if (l1_done) begin
                        transfer_index <= 0;
                        state <= READ_L1;
                    end
                end

                READ_L1: begin
                    state <= WRITE_L1;
                end

                WRITE_L1: begin
                    if (l2_load_ready) begin
                        if (transfer_index == 127) begin
                            transfer_index <= 0;
                            state <= START_L2;
                        end else begin
                            transfer_index <= transfer_index + 1'b1;
                            state <= READ_L1;
                        end
                    end
                end

                START_L2: begin
                    state <= WAIT_L2;
                end

                WAIT_L2: begin
                    if (l2_done) begin
                        transfer_index <= 0;
                        state <= READ_L2;
                    end
                end

                READ_L2: begin
                    state <= WRITE_L2;
                end

                WRITE_L2: begin
                    if (l3_load_ready) begin
                        if (transfer_index == 63) begin
                            transfer_index <= 0;
                            state <= START_L3;
                        end else begin
                            transfer_index <= transfer_index + 1'b1;
                            state <= READ_L2;
                        end
                    end
                end

                START_L3: begin
                    state <= WAIT_L3;
                end

                WAIT_L3: begin
                    if (l3_done) begin
                        done <= 1;
                        state <= IDLE;
                    end
                end

                default: begin
                    state <= IDLE;
                end

            endcase
        end
    end

endmodule
