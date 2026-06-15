from quanser.hardware import HIL, MAX_STRING_LENGTH
from array import array


card = HIL("qube_servo3_usb", "0")
card.set_card_specific_options("pwm_en=1", MAX_STRING_LENGTH)
input_channels = array('I', [1])
output_channels = array('I', [0])
num_input_channels = len(input_channels)
num_output_channels = len(output_channels)
card.set_digital_directions(input_channels, num_input_channels, output_channels, num_output_channels)
card.write_digital(array('I',[0]),1,array('I',[1]))