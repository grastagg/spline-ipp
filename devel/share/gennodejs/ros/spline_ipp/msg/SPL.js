// Auto-generated. Do not edit!

// (in-package spline_ipp.msg)


"use strict";

const _serializer = _ros_msg_utils.Serialize;
const _arraySerializer = _serializer.Array;
const _deserializer = _ros_msg_utils.Deserialize;
const _arrayDeserializer = _deserializer.Array;
const _finder = _ros_msg_utils.Find;
const _getByteLength = _ros_msg_utils.getByteLength;

//-----------------------------------------------------------

class SPL {
  constructor(initObj={}) {
    if (initObj === null) {
      // initObj === null is a special case for deserialization where we don't initialize fields
      this.spline_x = null;
      this.spline_y = null;
    }
    else {
      if (initObj.hasOwnProperty('spline_x')) {
        this.spline_x = initObj.spline_x
      }
      else {
        this.spline_x = [];
      }
      if (initObj.hasOwnProperty('spline_y')) {
        this.spline_y = initObj.spline_y
      }
      else {
        this.spline_y = [];
      }
    }
  }

  static serialize(obj, buffer, bufferOffset) {
    // Serializes a message object of type SPL
    // Serialize message field [spline_x]
    bufferOffset = _arraySerializer.float64(obj.spline_x, buffer, bufferOffset, null);
    // Serialize message field [spline_y]
    bufferOffset = _arraySerializer.float64(obj.spline_y, buffer, bufferOffset, null);
    return bufferOffset;
  }

  static deserialize(buffer, bufferOffset=[0]) {
    //deserializes a message object of type SPL
    let len;
    let data = new SPL(null);
    // Deserialize message field [spline_x]
    data.spline_x = _arrayDeserializer.float64(buffer, bufferOffset, null)
    // Deserialize message field [spline_y]
    data.spline_y = _arrayDeserializer.float64(buffer, bufferOffset, null)
    return data;
  }

  static getMessageSize(object) {
    let length = 0;
    length += 8 * object.spline_x.length;
    length += 8 * object.spline_y.length;
    return length + 8;
  }

  static datatype() {
    // Returns string type for a message object
    return 'spline_ipp/SPL';
  }

  static md5sum() {
    //Returns md5sum for a message object
    return 'b2e64d36c552371f760d9e430de526bc';
  }

  static messageDefinition() {
    // Returns full string definition for message
    return `
    
    float64[] spline_x
    float64[] spline_y
    `;
  }

  static Resolve(msg) {
    // deep-construct a valid message object instance of whatever was passed in
    if (typeof msg !== 'object' || msg === null) {
      msg = {};
    }
    const resolved = new SPL(null);
    if (msg.spline_x !== undefined) {
      resolved.spline_x = msg.spline_x;
    }
    else {
      resolved.spline_x = []
    }

    if (msg.spline_y !== undefined) {
      resolved.spline_y = msg.spline_y;
    }
    else {
      resolved.spline_y = []
    }

    return resolved;
    }
};

module.exports = SPL;
