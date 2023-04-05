; Auto-generated. Do not edit!


(cl:in-package spline_ipp-msg)


;//! \htmlinclude LRM.msg.html

(cl:defclass <LRM> (roslisp-msg-protocol:ros-message)
  ((current_st
    :reader current_st
    :initarg :current_st
    :type cl:fixnum
    :initform 0)
   (light_reading
    :reader light_reading
    :initarg :light_reading
    :type cl:fixnum
    :initform 0))
)

(cl:defclass LRM (<LRM>)
  ())

(cl:defmethod cl:initialize-instance :after ((m <LRM>) cl:&rest args)
  (cl:declare (cl:ignorable args))
  (cl:unless (cl:typep m 'LRM)
    (roslisp-msg-protocol:msg-deprecation-warning "using old message class name spline_ipp-msg:<LRM> is deprecated: use spline_ipp-msg:LRM instead.")))

(cl:ensure-generic-function 'current_st-val :lambda-list '(m))
(cl:defmethod current_st-val ((m <LRM>))
  (roslisp-msg-protocol:msg-deprecation-warning "Using old-style slot reader spline_ipp-msg:current_st-val is deprecated.  Use spline_ipp-msg:current_st instead.")
  (current_st m))

(cl:ensure-generic-function 'light_reading-val :lambda-list '(m))
(cl:defmethod light_reading-val ((m <LRM>))
  (roslisp-msg-protocol:msg-deprecation-warning "Using old-style slot reader spline_ipp-msg:light_reading-val is deprecated.  Use spline_ipp-msg:light_reading instead.")
  (light_reading m))
(cl:defmethod roslisp-msg-protocol:serialize ((msg <LRM>) ostream)
  "Serializes a message object of type '<LRM>"
  (cl:let* ((signed (cl:slot-value msg 'current_st)) (unsigned (cl:if (cl:< signed 0) (cl:+ signed 256) signed)))
    (cl:write-byte (cl:ldb (cl:byte 8 0) unsigned) ostream)
    )
  (cl:let* ((signed (cl:slot-value msg 'light_reading)) (unsigned (cl:if (cl:< signed 0) (cl:+ signed 65536) signed)))
    (cl:write-byte (cl:ldb (cl:byte 8 0) unsigned) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 8) unsigned) ostream)
    )
)
(cl:defmethod roslisp-msg-protocol:deserialize ((msg <LRM>) istream)
  "Deserializes a message object of type '<LRM>"
    (cl:let ((unsigned 0))
      (cl:setf (cl:ldb (cl:byte 8 0) unsigned) (cl:read-byte istream))
      (cl:setf (cl:slot-value msg 'current_st) (cl:if (cl:< unsigned 128) unsigned (cl:- unsigned 256))))
    (cl:let ((unsigned 0))
      (cl:setf (cl:ldb (cl:byte 8 0) unsigned) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 8) unsigned) (cl:read-byte istream))
      (cl:setf (cl:slot-value msg 'light_reading) (cl:if (cl:< unsigned 32768) unsigned (cl:- unsigned 65536))))
  msg
)
(cl:defmethod roslisp-msg-protocol:ros-datatype ((msg (cl:eql '<LRM>)))
  "Returns string type for a message object of type '<LRM>"
  "spline_ipp/LRM")
(cl:defmethod roslisp-msg-protocol:ros-datatype ((msg (cl:eql 'LRM)))
  "Returns string type for a message object of type 'LRM"
  "spline_ipp/LRM")
(cl:defmethod roslisp-msg-protocol:md5sum ((type (cl:eql '<LRM>)))
  "Returns md5sum for a message object of type '<LRM>"
  "1be9638f07c9dd0a630e8ea24804c0a0")
(cl:defmethod roslisp-msg-protocol:md5sum ((type (cl:eql 'LRM)))
  "Returns md5sum for a message object of type 'LRM"
  "1be9638f07c9dd0a630e8ea24804c0a0")
(cl:defmethod roslisp-msg-protocol:message-definition ((type (cl:eql '<LRM>)))
  "Returns full string definition for message of type '<LRM>"
  (cl:format cl:nil "int8 current_st~%int16 light_reading~%~%"))
(cl:defmethod roslisp-msg-protocol:message-definition ((type (cl:eql 'LRM)))
  "Returns full string definition for message of type 'LRM"
  (cl:format cl:nil "int8 current_st~%int16 light_reading~%~%"))
(cl:defmethod roslisp-msg-protocol:serialization-length ((msg <LRM>))
  (cl:+ 0
     1
     2
))
(cl:defmethod roslisp-msg-protocol:ros-message-to-list ((msg <LRM>))
  "Converts a ROS message object to a list"
  (cl:list 'LRM
    (cl:cons ':current_st (current_st msg))
    (cl:cons ':light_reading (light_reading msg))
))
