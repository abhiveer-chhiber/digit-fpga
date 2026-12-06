
`timescale 1ns/1ps

module fixed_dense_layer_tb;

    logic clk = 0;
    always #5 clk = ~clk;

    logic reset = 1;
    logic start = 0;

    logic input_load_valid = 0;
    logic [1:0] input_load_address = 0;
    logic signed [11:0] input_load_value = 0;

    logic weight_load_valid = 0;
    logic [2:0] weight_load_address = 0;
    logic signed [11:0] weight_load_value = 0;

    logic bias_load_valid = 0;
    logic [0:0] bias_load_address = 0;
    logic signed [31:0] bias_load_value = 0;

    wire load_ready;

    logic [0:0] output_read_address = 0;
    wire signed [11:0] output_read_value;

    wire busy;
    wire done;
    wire accumulator_saturated;
    wire output_saturated;

    integer timeout_count;

    fixed_dense_layer #(
        .INPUT_SIZE(3),
        .OUTPUT_SIZE(2),
        .RELU_ENABLE(1)
    ) dut (
        .clk(clk),
        .reset(reset),
        .start(start),

        .input_load_valid(input_load_valid),
        .input_load_address(input_load_address),
        .input_load_value(input_load_value),

        .weight_load_valid(weight_load_valid),
        .weight_load_address(weight_load_address),
        .weight_load_value(weight_load_value),

        .bias_load_valid(bias_load_valid),
        .bias_load_address(bias_load_address),
        .bias_load_value(bias_load_value),

        .load_ready(load_ready),

        .output_read_address(output_read_address),
        .output_read_value(output_read_value),

        .busy(busy),
        .done(done),
        .accumulator_saturated(accumulator_saturated),
        .output_saturated(output_saturated)
    );

    task automatic write_input(
        input integer address,
        input integer value
    );
        begin
            @(negedge clk);
            input_load_address = address;
            input_load_value = value;
            input_load_valid = 1;

            @(posedge clk);
            #1;
            input_load_valid = 0;
        end
    endtask

    task automatic write_weight(
        input integer address,
        input integer value
    );
        begin
            @(negedge clk);
            weight_load_address = address;
            weight_load_value = value;
            weight_load_valid = 1;

            @(posedge clk);
            #1;
            weight_load_valid = 0;
        end
    endtask

    task automatic write_bias(
        input integer address,
        input integer value
    );
        begin
            @(negedge clk);
            bias_load_address = address;
            bias_load_value = value;
            bias_load_valid = 1;

            @(posedge clk);
            #1;
            bias_load_valid = 0;
        end
    endtask

    initial begin
        #100000;
        $fatal(1, "Simulation timed out");
    end

    initial begin

        // Reset.
        repeat (2) @(posedge clk);
        @(negedge clk);
        reset = 0;

        // Load three Q6 input activations.
        write_input(0, 64);
        write_input(1, -32);
        write_input(2, 16);

        // Load row-major Q6 weights.
        // Matrix: [ [64, -64],
        //           [32,  64],
        //           [-64, 32] ]
        write_weight(0, 64);
        write_weight(1, -64);
        write_weight(2, 32);
        write_weight(3, 64);
        write_weight(4, -64);
        write_weight(5, 32);

        // Load Q12 biases.
        write_bias(0, 4096);
        write_bias(1, 8192);

        if (load_ready !== 1)
            $fatal(1, "Layer is not ready after loading");

        // Start the dense layer.
        @(negedge clk);
        start = 1;

        @(posedge clk);
        #1;
        start = 0;

        if (busy !== 1)
            $fatal(1, "Layer did not become busy");

        // Wait for completion.
        timeout_count = 0;

        while (done !== 1'b1 && timeout_count < 100) begin
            @(posedge clk);
            #1;
            timeout_count = timeout_count + 1;
        end

        if (done !== 1'b1)
            $fatal(1, "Dense layer failed to complete");

        if (busy !== 0)
            $fatal(1, "Layer remained busy after completion");

        if (accumulator_saturated !== 0)
            $fatal(1, "Unexpected accumulator saturation");

        if (output_saturated !== 0)
            $fatal(1, "Unexpected output saturation");

        // Read output neuron zero.
        @(negedge clk);
        output_read_address = 0;

        @(posedge clk);
        #1;

        if ($signed(output_read_value) !== 96)
            $fatal(1, "Output 0: expected 96, got %0d",
                $signed(output_read_value));

        // Read output neuron one.
        @(negedge clk);
        output_read_address = 1;

        @(posedge clk);
        #1;

        if ($signed(output_read_value) !== 40)
            $fatal(1, "Output 1: expected 40, got %0d",
                $signed(output_read_value));

        $display("PASS: Both dense-layer outputs matched expected Q6 values");
        $display("PASS: Input, weight, and bias memory loading");
        $display("PASS: Neuron reuse and output storage");
        $display("PASS: Completion and saturation signals");

        $finish;
    end

endmodule
