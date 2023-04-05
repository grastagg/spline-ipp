; Auto-generated. Do not edit!


(cl:in-package spline_ipp-msg)


;//! \htmlinclude SPL.msg.html

(cl:defclass <SPL> (roslisp-msg-protocol:ros-message)
  ((spline_x
    :reader spline_x
    :initarg :spline_x
    :type (cl:vector cl:float)
   :initform (cl:make-array 0 :element-type 'cl:float :initial-element 0.0))
   (spline_y
    :reader spline_y
    :initarg :spline_y
    :type (cl:vector cl:float)
   :initform (cl:make-array 0 :element-type 'cl:float :initial-element 0.0)))
)

(cl:defclass SPL (<SPL>)
  ())

(cl:defmethod cl:initialize-instance :after ((m <SPL>) cl:&rest args)
  (cl:declare (cl:ignorable args))
  (cl:unless (cl:typep m 'SPL)
    (roslisp-msg-protocol:msg-deprecation-warning "using old message class name spline_ipp-msg:<SPL> is deprecated: use spline_ipp-msg:SPL instead.")))

(cl:ensure-generic-function 'spline_x-val :lambda-list '(m))
(cl:defmethod spline_x-val ((m <SPL>))
  (roslisp-msg-protocol:msg-deprecation-warning "Using old-style slot reader spline_ipp-msg:spline_x-val is deprecated.  Use spline_ipp-msg:spline_x instead.")
  (spline_x m))

(cl:ensure-generic-function 'spline_y-val :lambda-list '(m))
(cl:defmethod spline_y-val ((m <SPL>))
  (roslisp-msg-protocol:msg-deprecation-warning "Using old-style slot reader spline_ipp-msg:spline_y-val is deprecated.  Use spline_ipp-msg:spline_y instead.")
  (spline_y m))
(cl:defmethod roslisp-msg-protocol:serialize ((msg <SPL>) ostream)
  "Serializes a message object of type '<SPL>"
  (cl:let ((__ros_arr_len (cl:length (cl:slot-value msg 'spline_x))))
    (cl:write-byte (cl:ldb (cl:byte 8 0) __ros_arr_len) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 8) __ros_arr_len) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 16) __ros_arr_len) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 24) __ros_arr_len) ostream))
  (cl:map cl:nil #'(cl:lambda (ele) (cl:let ((bits (roslisp-utils:encode-double-float-bits ele)))
    (cl:write-byte (cl:ldb (cl:byte 8 0) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 8) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 16) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 24) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 32) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 40) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 48) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 56) bits) ostream)))
   (cl:slot-value msg 'spline_x))
  (cl:let ((__ros_arr_len (cl:length (cl:slot-value msg 'spline_y))))
    (cl:write-byte (cl:ldb (cl:byte 8 0) __ros_arr_len) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 8) __ros_arr_len) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 16) __ros_arr_len) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 24) __ros_arr_len) ostream))
  (cl:map cl:nil #'(cl:lambda (ele) (cl:let ((bits (roslisp-utils:encode-double-float-bits ele)))
    (cl:write-byte (cl:ldb (cl:byte 8 0) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 8) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 16) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 24) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 32) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 40) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 48) bits) ostream)
    (cl:write-byte (cl:ldb (cl:byte 8 56) bits) ostream)))
   (cl:slot-value msg 'spline_y))
)
(cl:defmethod roslisp-msg-protocol:deserialize ((msg <SPL>) istream)
  "Deserializes a message object of type '<SPL>"
  (cl:let ((__ros_arr_len 0))
    (cl:setf (cl:ldb (cl:byte 8 0) __ros_arr_len) (cl:read-byte istream))
    (cl:setf (cl:ldb (cl:byte 8 8) __ros_arr_len) (cl:read-byte istream))
    (cl:setf (cl:ldb (cl:byte 8 16) __ros_arr_len) (cl:read-byte istream))
    (cl:setf (cl:ldb (cl:byte 8 24) __ros_arr_len) (cl:read-byte istream))
  (cl:setf (cl:slot-value msg 'spline_x) (cl:make-array __ros_arr_len))
  (cl:let ((vals (cl:slot-value msg 'spline_x)))
    (cl:dotimes (i __ros_arr_len)
    (cl:let ((bits 0))
      (cl:setf (cl:ldb (cl:byte 8 0) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 8) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 16) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 24) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 32) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 40) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 48) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 56) bits) (cl:read-byte istream))
    (cl:setf (cl:aref vals i) (roslisp-utils:decode-double-float-bits bits))))))
  (cl:let ((__ros_arr_len 0))
    (cl:setf (cl:ldb (cl:byte 8 0) __ros_arr_len) (cl:read-byte istream))
    (cl:setf (cl:ldb (cl:byte 8 8) __ros_arr_len) (cl:read-byte istream))
    (cl:setf (cl:ldb (cl:byte 8 16) __ros_arr_len) (cl:read-byte istream))
    (cl:setf (cl:ldb (cl:byte 8 24) __ros_arr_len) (cl:read-byte istream))
  (cl:setf (cl:slot-value msg 'spline_y) (cl:make-array __ros_arr_len))
  (cl:let ((vals (cl:slot-value msg 'spline_y)))
    (cl:dotimes (i __ros_arr_len)
    (cl:let ((bits 0))
      (cl:setf (cl:ldb (cl:byte 8 0) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 8) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 16) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 24) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 32) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 40) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 48) bits) (cl:read-byte istream))
      (cl:setf (cl:ldb (cl:byte 8 56) bits) (cl:read-byte istream))
    (cl:setf (cl:aref vals i) (roslisp-utils:decode-double-float-bits bits))))))
  msg
)
(cl:defmethod roslisp-msg-protocol:ros-datatype ((msg (cl:eql '<SPL>)))
  "Returns string type for a message object of type '<SPL>"
  "spline_ipp/SPL")
(cl:defmethod roslisp-msg-protocol:ros-datatype ((msg (cl:eql 'SPL)))
  "Returns string type for a message object of type 'SPL"
  "spline_ipp/SPL")
(cl:defmethod roslisp-msg-protocol:md5sum ((type (cl:eql '<SPL>)))
  "Returns md5sum for a message object of type '<SPL>"
  "b2e64d36c552371f760d9e430de526bc")
(cl:defmethod roslisp-msg-protocol:md5sum ((type (cl:eql 'SPL)))
  "Returns md5sum for a message object of type 'SPL"
  "b2e64d36c552371f760d9e430de526bc")
(cl:defmethod roslisp-msg-protocol:message-definition ((type (cl:eql '<SPL>)))
  "Returns full string definition for message of type '<SPL>"
  (cl:format cl:nil "~%float64[] spline_x~%float64[] spline_y~%~%"))
(cl:defmethod roslisp-msg-protocol:message-definition ((type (cl:eql 'SPL)))
  "Returns full string definition for message of type 'SPL"
  (cl:format cl:nil "~%float64[] spline_x~%float64[] spline_y~%~%"))
(cl:defmethod roslisp-msg-protocol:serialization-length ((msg <SPL>))
  (cl:+ 0
     4 (cl:reduce #'cl:+ (cl:slot-value msg 'spline_x) :key #'(cl:lambda (ele) (cl:declare (cl:ignorable ele)) (cl:+ 8)))
     4 (cl:reduce #'cl:+ (cl:slot-value msg 'spline_y) :key #'(cl:lambda (ele) (cl:declare (cl:ignorable ele)) (cl:+ 8)))
))
(cl:defmethod roslisp-msg-protocol:ros-message-to-list ((msg <SPL>))
  "Converts a ROS message object to a list"
  (cl:list 'SPL
    (cl:cons ':spline_x (spline_x msg))
    (cl:cons ':spline_y (spline_y msg))
))
