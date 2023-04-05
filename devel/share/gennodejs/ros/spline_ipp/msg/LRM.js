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

class LRM {
  constructor(initObj={}) {
    if (initObj === null) {
      // initObj === null is a special case for deserialization where we don't initialize fields
      this.current_st = null;
      this.light_reading = null;
    }
    else {
      if (initObj.hasOwnProperty('current_st')) {
        this.current_st = initObj.current_st
      }
      else {
        this.current_st = 0;
      }
      if (initObj.hasOwnProperty('light_reading')) {
        this.light_reading = initObj.light_reading
      }
      else {
        this.light_reading = 0;
      }
    }
  }

  static serialize(obj, buffer, bufferOffset) {
    // Serializes a message object of type LRM
    // Serialize message field [current_st]
    bufferOffset = _serializer.int8(obj.current_st, buffer, bufferOffset);
    // Serialize message field [light_reading]
    bufferOffset = _serializer.int16(obj.light_reading, buffer, bufferOffset);
    return bufferOffset;
  }

  static deserialize(buffer, bufferOffset=[0]) {
    //deserializes a message object of type LRM
    let len;
    let data = new LRM(null);
    // Deserialize message field [current_st]
    data.current_st = _deserializer.int8(buffer, bufferOffset);
    // Deserialize message field [light_reading]
    data.light_reading = _deserializer.int16(buffer, bufferOffset);
    return data;
  }

  static getMessageSize(object) {
    return 3;
  }

  static datatype() {
    // Returns string type for a message object
    return 'spline_ipp/LRM';
  }

  static md5sum() {
    //Returns md5sum for a message object
    return '1be9638f07c9dd0a630e8ea24804c0a0';
  }

  static messageDefinition() {
    // Returns full string definition for message
    return `
    int8 current_st
    int16 light_reading
    `;
  }

  static Resolve(msg) {
    // deep-construct a valid message object instance of whatever was passed in
    if (typeof msg !== 'object' || msg === null) {
      msg = {};
    }
    const resolved = new LRM(null);
    if (msg.current_st !== undefined) {
      resolved.current_st = msg.current_st;
    }
    else {
      resolved.current_st = 0
    }

    if (msg.light_reading !== undefined) {
      resolved.light_reading = msg.light_reading;
    }
    else {
      resolved.light_reading = 0
    }

    return resolved;
    }
};

module.exports = LRM;
